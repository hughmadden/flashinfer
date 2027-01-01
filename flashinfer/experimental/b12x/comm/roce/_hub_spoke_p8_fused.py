"""Fused ABI-16 hub-and-spoke RoCE <-> TrellisMX P8 peer kernels (FP8 wire).

Eliminates the peer-side BF16 hidden/output DRAM round-trips between the ABI-16
RoCE transport and b12x's in-tree P8 runtime (``b12x.moe._shared.p8``):

1. ``PeerRecvP8PrepackLaunch`` reads FP8 E4M3 + UE8M0 directly from the RoCE
   receive slot into registers, applies the exact P8 input boundary
   (``FP8 -> BF16 -> FP16 -> H512 -> gate_up_suh -> H128 -> K32 permute ->
   E4M3/UE8M0``), writes ``packed_a`` and ``scale_flat`` directly into the P8
   arena (both ``rp2`` two-plane decode and ``1plane`` grouped prefill layouts),
   copies live ``topk_ids``/``topk_weights``, masks padded route rows to
   ``(-1, 0.0)``, and posts the peer credit.
2. ``P8CoupledReducePeerGatherSendLaunch`` reads P8 ``route_output`` (``FP32``
   or pre-H128 ``FP16``) for ``0..t_live`` only, runs the exact deterministic
   router-order FP32 weighted reduction and final normalized ``H512`` (plus
   ``H128`` + ``down_svh`` when ``fp16_route_output=True``), rounds through
   BF16 in registers for bit-exact parity with the unfused path, quantizes
   directly to FP8 E4M3 + UE8M0 into ``send_buf[slot]``, and rings
   ``CTRL15_SEQ`` from the last CTA.

This module lives under ``b12x/comm/roce/`` so it does not modify any pinned
source file under ``b12x/moe/_shared/p8/``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ._hub_spoke_cute import (
    CTRL15_CREDIT,
    CTRL15_ERROR,
    CTRL15_ERROR_HCA,
    CTRL15_ERROR_KIND,
    CTRL15_ERROR_PEER,
    CTRL15_PIPE_DONE,
    CTRL15_SEQ,
    CTRL15_SLOT_KIND,
    CTRL15_SLOT_NBYTES,
    CTRL16_HUB_RANK,
    CTRL16_PEER_NBYTES,
    CTRL16_PEER_OFFSET,
    CTRL16_PROXY_ABORT,
    ERROR_KIND_PROXY_ABORT,
    ERROR_KIND_TIMEOUT,
    FP8_GROUP_SIZE,
    KIND_HUB_SPOKE_GATHER,
    PACKET_HEADER_BYTES,
    PAYLOAD_FORMAT_FP8_E4M3_UE8M0,
    ROCE_ABI_VERSION_16,
    ROCE_FLAG_STRIDE,
    ROCE_MAX_PEERS,
    ROCE_MAX_RAILS,
    ROCE_SLOTS,
    _require_cute,
)

P8_FUSED_WIRE_COMPILE_VERSION = 4

_PREPARED_P8_FUSED_LAUNCHERS: set[tuple[object, ...]] = set()


def _build_p8_fused_launch_classes():
    c = _require_cute()
    cuda = c["cuda"]
    cutlass = c["cutlass"]
    cute = c["cute"]
    Float32 = c["Float32"]
    Int32 = c["Int32"]
    Int64 = c["Int64"]
    Uint32 = c["Uint32"]
    Uint64 = c["Uint64"]
    llvm = c["llvm"]
    T = c["T"]
    dsl_user_op = c["dsl_user_op"]
    _asm = c["_asm"]
    atomic_add_relaxed_gpu_u32 = c["atomic_add_relaxed_gpu_u32"]
    f32_as_u32 = c["f32_as_u32"]
    fence_sc_gpu = c["fence_sc_gpu"]
    fence_sc_sys = c["fence_sc_sys"]
    ld_relaxed_gpu_u32 = c["ld_relaxed_gpu_u32"]
    ld_relaxed_gpu_u64 = c["ld_relaxed_gpu_u64"]
    ld_relaxed_sys_u32 = c["ld_relaxed_sys_u32"]
    pack_f32x2_to_bf16x2 = c["pack_f32x2_to_bf16x2"]
    st_release_gpu_u64 = c["st_release_gpu_u64"]
    st_relaxed_sys_u32 = c["st_relaxed_sys_u32"]
    st_relaxed_sys_u64 = c["st_relaxed_sys_u64"]
    u32_as_f32 = c["u32_as_f32"]
    unpack_bf16x2 = c["unpack_bf16x2"]

    from b12x._lib.intrinsics.atomics import (
        ld_shared_f32,
        st_shared_f32,
        st_shared_v4_f32,
    )
    from b12x._lib.intrinsics.conversion import (
        cvt_e4m3x4_to_f32x4,
        cvt_f32x4_to_e4m3x4,
        pow2_ceil_ue8m0,
        ue8m0_to_output_scale,
    )
    from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
    from b12x._lib.intrinsics.memory import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
    from b12x.moe._shared.p8.kernels.p8_coupled_topk import (
        _p8_ld_global_cs_v2_u32,
        _p8_ld_global_cs_v4_f32,
        _p8_ld_global_nc_f16x4_to_f32x4,
        _p8_ld_shared_v4_f32,
        _p8_mul_rn_f32,
        _p8_unpack_f16x4_to_f32x4,
    )
    from b12x.moe._shared.p8.kernels.route_hoist_dynamic import (
        _p8_h512_mix_reference_order,
        _p8_had128_quad_reference_order,
        _p8_had128_quad_unnormalized,
    )

    # Bind CuTe/CUTLASS annotation symbols at module scope for eval_str=True.
    globals().update(
        cuda=cuda,
        cutlass=cutlass,
        cute=cute,
        Float32=Float32,
        Int32=Int32,
        Int64=Int64,
        Uint32=Uint32,
        Uint64=Uint64,
    )

    @dsl_user_op
    def ld_acquire_sys_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
        return Uint64(
            _asm(
                T.i64(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.acquire.sys.global.u64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_release_gpu_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            "st.release.gpu.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_release_sys_u64(addr: Int64, value: Uint64, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(value).ir_value(loc=loc, ip=ip)],
            "st.release.sys.global.u64 [$0], $1;",
            "l,l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.f32 $0, [$1];",
                "=f,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_global_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_u64(addr: Int64, value: Uint64, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(value).ir_value(loc=loc, ip=ip)],
            "st.global.u64 [$0], $1;",
            "l,l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_relaxed_sys_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.relaxed.sys.global.u8 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_bfly_f32(val: Float32, offset: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(val).ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(val).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
                "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def f32_abs(value: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(value).ir_value(loc=loc, ip=ip)],
                "abs.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def f32_max(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "max.f32 $0, $1, $2;",
                "=f,f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def unpack_e4m3x4_scaled_bf16_f16_f32(
        packed_e4m3x4: Uint32, scale: Float32, *, loc=None, ip=None
    ):
        """Dequant E4M3x4 * scale and round through BF16 -> FP16 -> FP32 in registers."""
        result = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            [Uint32(packed_e4m3x4).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 e01, e23, h0, h1, h2, h3, b0, b1, b2, b3;
                .reg .b32 p01, p23;
                .reg .f32 f0, f1, f2, f3;
                mov.b32 {e01, e23}, $4;
                cvt.rn.f16x2.e4m3x2 p01, e01;
                cvt.rn.f16x2.e4m3x2 p23, e23;
                mov.b32 {h0, h1}, p01;
                mov.b32 {h2, h3}, p23;
                cvt.f32.f16 f0, h0; mul.rn.f32 f0, f0, $5; cvt.rn.bf16.f32 b0, f0; cvt.f32.bf16 f0, b0; cvt.rn.f16.f32 h0, f0; cvt.f32.f16 $0, h0;
                cvt.f32.f16 f1, h1; mul.rn.f32 f1, f1, $5; cvt.rn.bf16.f32 b1, f1; cvt.f32.bf16 f1, b1; cvt.rn.f16.f32 h1, f1; cvt.f32.f16 $1, h1;
                cvt.f32.f16 f2, h2; mul.rn.f32 f2, f2, $5; cvt.rn.bf16.f32 b2, f2; cvt.f32.bf16 f2, b2; cvt.rn.f16.f32 h2, f2; cvt.f32.f16 $2, h2;
                cvt.f32.f16 f3, h3; mul.rn.f32 f3, f3, $5; cvt.rn.bf16.f32 b3, f3; cvt.f32.bf16 f3, b3; cvt.rn.f16.f32 h3, f3; cvt.f32.f16 $3, h3;
            }
            """,
            "=f,=f,=f,=f,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @dsl_user_op
    def scale_bf16x2_to_e4m3x2(
        packed_bf16x2: Uint32, inv_scale: Float32, *, loc=None, ip=None
    ) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(packed_bf16x2).ir_value(loc=loc, ip=ip),
                    Float32(inv_scale).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .b16 b0, b1, e;
                    .reg .f32 f0, f1;
                    mov.b32 {b0, b1}, $1;
                    cvt.f32.bf16 f0, b0;
                    cvt.f32.bf16 f1, b1;
                    mul.rn.f32 f0, f0, $2;
                    mul.rn.f32 f1, f1, $2;
                    min.f32 f0, f0, 0f43e00000;
                    max.f32 f0, f0, 0fc3e00000;
                    min.f32 f1, f1, 0f43e00000;
                    max.f32 f1, f1, 0fc3e00000;
                    cvt.rn.satfinite.e4m3x2.f32 e, f1, f0;
                    cvt.u32.u16 $0, e;
                }
                """,
                "=r,r,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def spin_eq_or_abort_sys_u64(
        flag_addr: Int64,
        expected: Uint64,
        abort_addr: Int64,
        limit: Uint32,
        backoff_ns: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Int64(flag_addr).ir_value(loc=loc, ip=ip),
                    Uint64(expected).ir_value(loc=loc, ip=ip),
                    Int64(abort_addr).ir_value(loc=loc, ip=ip),
                    Uint32(limit).ir_value(loc=loc, ip=ip),
                    Uint32(backoff_ns).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .pred pending, aborted, expired, do_sleep;
                    .reg .b64 seen, ab;
                    .reg .b32 polls;
                    mov.u32 polls, 0;
                    mov.u32 $0, 0;
                    setp.ne.u32 do_sleep, $5, 0;
                hs_p8_flag_loop:
                    ld.acquire.sys.global.u64 ab, [$3];
                    setp.ne.u64 aborted, ab, 0;
                    @aborted bra hs_p8_flag_abort;
                    ld.acquire.sys.global.u64 seen, [$1];
                    setp.eq.u64 pending, seen, $2;
                    @pending bra hs_p8_flag_ok;
                    add.u32 polls, polls, 1;
                    setp.ge.u32 expired, polls, $4;
                    @expired bra hs_p8_flag_timeout;
                    @do_sleep nanosleep.u32 $5;
                    bra hs_p8_flag_loop;
                hs_p8_flag_abort:
                    mov.u32 $0, 2;
                    bra hs_p8_flag_ok;
                hs_p8_flag_timeout:
                    mov.u32 $0, 1;
                hs_p8_flag_ok:
                }
                """,
                "=&r,l,l,l,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def spin_ge_or_abort_sys_u64(
        addr: Int64,
        needed: Uint64,
        abort_addr: Int64,
        limit: Uint32,
        backoff_ns: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Uint64(needed).ir_value(loc=loc, ip=ip),
                    Int64(abort_addr).ir_value(loc=loc, ip=ip),
                    Uint32(limit).ir_value(loc=loc, ip=ip),
                    Uint32(backoff_ns).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .pred ready, aborted, expired, do_sleep;
                    .reg .b64 seen, diff, ab;
                    .reg .b32 polls;
                    mov.u32 polls, 0;
                    mov.u32 $0, 0;
                    setp.ne.u32 do_sleep, $5, 0;
                hs_p8_ge_loop:
                    ld.acquire.sys.global.u64 ab, [$3];
                    setp.ne.u64 aborted, ab, 0;
                    @aborted bra hs_p8_ge_abort;
                    ld.acquire.sys.global.u64 seen, [$1];
                    sub.u64 diff, seen, $2;
                    setp.ge.s64 ready, diff, 0;
                    @ready bra hs_p8_ge_ok;
                    add.u32 polls, polls, 1;
                    setp.ge.u32 expired, polls, $4;
                    @expired bra hs_p8_ge_timeout;
                    @do_sleep nanosleep.u32 $5;
                    bra hs_p8_ge_loop;
                hs_p8_ge_abort:
                    mov.u32 $0, 2;
                    bra hs_p8_ge_ok;
                hs_p8_ge_timeout:
                    mov.u32 $0, 1;
                hs_p8_ge_ok:
                }
                """,
                "=&r,l,l,l,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _align16(x: Int64) -> Int64:
        return ((x + Int64(15)) // Int64(16)) * Int64(16)

    @cute.jit
    def _read_t_live(num_valid_addr: Int64, static_t: Int32, max_tokens: Int32) -> Int32:
        t_val = static_t
        if num_valid_addr != Int64(0):
            t_val = Int32(ld_global_u32(num_valid_addr))
        if t_val < Int32(0):
            t_val = Int32(0)
        if t_val > max_tokens:
            t_val = max_tokens
        return t_val

    @cute.jit
    def _ue8m0_from_amax(amax: Float32):
        byte_u32 = Uint32(1)
        if amax > Float32(0.0):
            raw_bits = f32_as_u32(amax * Float32(1.0 / 448.0))
            if raw_bits >= Uint32(0x7F000000):
                byte_u32 = Uint32(254)
            else:
                exp = ((raw_bits + Uint32(0x007FFFFF)) >> Uint32(23)) & Uint32(0xFF)
                if exp < Uint32(1):
                    exp = Uint32(1)
                if exp > Uint32(254):
                    exp = Uint32(254)
                byte_u32 = exp
        inv_scale = u32_as_f32((Uint32(254) - byte_u32) << Uint32(23))
        return byte_u32, inv_scale

    @cute.jit
    def _ue8m0_to_scale(byte_u32: Uint32) -> Float32:
        bits = Uint32(0x00400000)
        if byte_u32 != Uint32(0):
            bits = byte_u32 << Uint32(23)
        return u32_as_f32(bits)

    @cute.jit
    def _write_header(
        base_addr: Int64,
        seq: Uint64,
        layer_idx: Uint32,
        t_live: Int32,
        flags: Uint32,
        payload_format: Uint32,
        hidden_dim: Uint32,
        topk: Uint32,
    ) -> None:
        st_global_u64(base_addr + Int64(0), seq)
        st_global_u32(base_addr + Int64(8), layer_idx)
        st_global_u32(base_addr + Int64(12), Uint32(t_live))
        st_global_u32(base_addr + Int64(16), flags)
        st_global_u32(base_addr + Int64(20), payload_format)
        st_global_u32(base_addr + Int64(24), hidden_dim)
        st_global_u32(base_addr + Int64(28), topk)
        for i in cutlass.range_constexpr(8):
            st_global_u32(base_addr + Int64(32 + i * 4), Uint32(0))

    @cute.jit
    def _record_error(
        ctrl_base: Int64,
        poison_addr: Int64,
        seq: Uint64,
        peer: Uint32,
        rail: Uint32,
        kind: Uint32,
    ) -> None:
        st_relaxed_sys_u32(ctrl_base + Int64(CTRL15_ERROR_PEER), peer)
        st_relaxed_sys_u32(ctrl_base + Int64(CTRL15_ERROR_HCA), rail)
        st_relaxed_sys_u32(ctrl_base + Int64(CTRL15_ERROR_KIND), kind)
        fence_sc_sys()
        st_relaxed_sys_u64(ctrl_base + Int64(CTRL15_ERROR), seq)
        st_release_gpu_u64(poison_addr, seq)

    class _PeerRecvP8PrepackLaunch:
        """Fuse FP8 RoCE peer receive with P8 H512/suh/H128/MXFP8 prepacking."""

        shared_words = 512

        def __init__(
            self,
            rank: int,
            hca_count: int,
            rp2_mode: bool,
            inline_wait: bool,
        ) -> None:
            self._rank = int(rank)
            self._hca_count = int(hca_count)
            self._rp2_mode = bool(rp2_mode)
            self._inline_wait = bool(inline_wait)

        @cute.jit
        def __call__(
            self,
            packed_a_addr: Int64,
            scale_addr: Int64,
            gate_up_suh_addr: Int64,
            rp2_stride: Int32,
            topk_ids_out_addr: Int64,
            topk_weights_out_addr: Int64,
            num_valid_out_addr: Int64,
            max_tokens: Int32,
            hidden_dim: Int32,
            topk: Int32,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            tail_counter_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            grid_x: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                packed_a_addr,
                scale_addr,
                gate_up_suh_addr,
                rp2_stride,
                topk_ids_out_addr,
                topk_weights_out_addr,
                num_valid_out_addr,
                max_tokens,
                hidden_dim,
                topk,
                recv_base,
                flag_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                tail_counter_ptr,
                failed_ptr,
                t_live_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[128, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            packed_a_addr: Int64,
            scale_addr: Int64,
            gate_up_suh_addr: Int64,
            rp2_stride: Int32,
            topk_ids_out_addr: Int64,
            topk_weights_out_addr: Int64,
            num_valid_out_addr: Int64,
            max_tokens: Int32,
            hidden_dim: Int32,
            topk: Int32,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            tail_counter_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            tid = Int32(tidx)
            bid = Int32(bidx)
            gd = Int32(gdim)
            warp_idx = tid >> Int32(5)
            lane = tid & Int32(31)

            smem = cutlass.utils.SmemAllocator()

            @cute.struct
            class Storage:
                words: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint32, self.shared_words], 128
                ]

            storage = smem.allocate(Storage)
            smem_base = shared_ptr_to_u32(storage.words.data_ptr())

            seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
            slot = Int64(seq & Uint64(1))
            recv_slot = recv_base + slot * slot_bytes

            if cutlass.const_expr(self._inline_wait):
                if tid == Int32(0):
                    if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    else:
                        abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                        err = Uint32(0)
                        err_rail = Uint32(0)
                        for r in cutlass.range_constexpr(self._hca_count):
                            if err == Uint32(0):
                                flag_addr = flag_base + (
                                    slot * Int64(self._hca_count) + Int64(r)
                                ) * Int64(ROCE_FLAG_STRIDE)
                                st = spin_eq_or_abort_sys_u64(
                                    flag_addr, seq, abort_addr, spin_limit, poll_backoff_ns
                                )
                                if st != Uint32(0):
                                    err = st
                                    err_rail = Uint32(r)
                        if err != Uint32(0):
                            ek = Uint32(ERROR_KIND_TIMEOUT)
                            if err == Uint32(2):
                                ek = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(ctrl_base, poison_ptr, seq, Uint32(0), err_rail, ek)
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            t_hdr = ld_relaxed_sys_u32(recv_slot + Int64(12))
                            st_release_gpu_u32(t_live_ptr, t_hdr)
                            if num_valid_out_addr != Int64(0):
                                st_global_u32(num_valid_out_addr, t_hdr)
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                cute.arch.sync_threads()

            if ld_relaxed_gpu_u64(failed_ptr) == Uint64(0):
              if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                t_live = Int32(ld_relaxed_gpu_u32(t_live_ptr))
                if t_live < Int32(0):
                    t_live = Int32(0)
                if t_live > max_tokens:
                    t_live = max_tokens
                index = bid * Int32(128) + tid
                stride = gd * Int32(128)
                hidden_off = Int64(PACKET_HEADER_BYTES)
                hidden_bytes = Int64(t_live) * Int64(hidden_dim)
                scales_off = _align16(hidden_off + hidden_bytes)
                n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
                h512_per_row = hidden_dim >> Int32(9)
                words_per_row = hidden_dim >> Int32(2)
                scale_words_per_row = n_groups >> Int32(2)
                total_units = t_live * h512_per_row
                quarter = warp_idx
                warp_smem = smem_base + quarter * Int32(512)
                block = lane >> Int32(3)
                word = lane & Int32(7)

                unit = bid
                while unit < total_units:
                    tok = Int32(0)
                    h512 = Int32(0)
                    if h512_per_row == Int32(8):
                        tok = unit >> Int32(3)
                        h512 = unit & Int32(7)
                    elif h512_per_row == Int32(10):
                        tok = ((Int64(unit) * Int64(0xCCCCCCCD)) >> Int64(35)).to(Int32)
                        h512 = unit - tok * Int32(10)
                    else:
                        tok = unit // h512_per_row
                        h512 = unit - tok * h512_per_row
                    col = h512 * Int32(512) + quarter * Int32(128) + (lane << Int32(2))
                    s_col = h512 * Int32(16) + quarter * Int32(4)
                    s_word = Uint32(0)
                    if lane == Int32(0):
                        s_word = ld_relaxed_sys_u32(
                            recv_slot + scales_off + Int64(tok * n_groups + s_col)
                        )
                    q_word = ld_relaxed_sys_u32(
                        recv_slot + hidden_off + Int64(tok) * Int64(hidden_dim) + Int64(col)
                    )
                    s_bcast = shfl_idx_u32(s_word, Int32(0))
                    scale_f = _ue8m0_to_scale((s_bcast >> Uint32(block * Int32(8))) & Uint32(0xFF))
                    x0, x1, x2, x3 = unpack_e4m3x4_scaled_bf16_f16_f32(q_word, scale_f)
                    q0, q1, q2, q3 = _p8_had128_quad_unnormalized(x0, x1, x2, x3, lane)
                    st_shared_f32(warp_smem + lane * Int32(16), q0)
                    st_shared_f32(warp_smem + lane * Int32(16) + Int32(4), q1)
                    st_shared_f32(warp_smem + lane * Int32(16) + Int32(8), q2)
                    st_shared_f32(warp_smem + lane * Int32(16) + Int32(12), q3)
                    cute.arch.sync_threads()
                    mixed = cute.make_rmem_tensor((4,), cutlass.Float32)
                    for component in cutlass.range_constexpr(4):
                        c_off = lane * Int32(16) + Int32(component * 4)
                        v0 = ld_shared_f32(smem_base + c_off)
                        v1 = ld_shared_f32(smem_base + Int32(512) + c_off)
                        v2 = ld_shared_f32(smem_base + Int32(1024) + c_off)
                        v3 = ld_shared_f32(smem_base + Int32(1536) + c_off)
                        y0, y1, y2, y3 = _p8_h512_mix_reference_order(v0, v1, v2, v3)
                        ym = y0
                        if quarter == Int32(1):
                            ym = y1
                        elif quarter == Int32(2):
                            ym = y2
                        elif quarter == Int32(3):
                            ym = y3
                        mixed[component] = ym
                    cute.arch.sync_threads()
                    su0, su1, su2, su3 = _p8_ld_global_nc_f16x4_to_f32x4(
                        gate_up_suh_addr + Int64(col) * Int64(2)
                    )
                    h0 = _p8_mul_rn_f32(mixed[0], su0)
                    h1 = _p8_mul_rn_f32(mixed[1], su1)
                    h2 = _p8_mul_rn_f32(mixed[2], su2)
                    h3 = _p8_mul_rn_f32(mixed[3], su3)
                    h0, h1, h2, h3 = _p8_had128_quad_reference_order(h0, h1, h2, h3, lane)
                    st_shared_f32(warp_smem + lane * Int32(16), h0)
                    st_shared_f32(warp_smem + lane * Int32(16) + Int32(4), h1)
                    st_shared_f32(warp_smem + lane * Int32(16) + Int32(8), h2)
                    st_shared_f32(warp_smem + lane * Int32(16) + Int32(12), h3)
                    cute.arch.sync_warp()
                    values4 = cute.make_rmem_tensor((4,), cutlass.Float32)
                    block_max = cutlass.Float32(0.0)
                    for elem in cutlass.range_constexpr(4):
                        i = word * Int32(4) + Int32(elem)
                        pi = (
                            (i & Int32(1))
                            | ((i >> Int32(2)) & Int32(2))
                            | ((i & Int32(4)) ^ ((i >> Int32(2)) & Int32(4)))
                            | ((i & Int32(2)) << Int32(2))
                            | (i & Int32(16))
                        )
                        val = ld_shared_f32(warp_smem + (block * Int32(32) + pi) * Int32(4))
                        values4[elem] = val
                        block_max = fmax_f32(block_max, fabs_f32(val))
                    cute.arch.sync_warp()
                    for offset in cutlass.range_constexpr(3):
                        other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                        block_max = fmax_f32(block_max, other)
                    rp2_scale, hi_byte = pow2_ceil_ue8m0(
                        block_max * cutlass.Float32(1.0 / 448.0)
                    )
                    hi_inv = ue8m0_to_output_scale(hi_byte)
                    hi_u32 = cvt_f32x4_to_e4m3x4(
                        values4[0] * hi_inv,
                        values4[1] * hi_inv,
                        values4[2] * hi_inv,
                        values4[3] * hi_inv,
                    )
                    col_word = h512 * Int32(128) + quarter * Int32(32) + lane
                    st_global_u32(
                        packed_a_addr + (Int64(tok) * Int64(words_per_row) + Int64(col_word)) * Int64(4),
                        hi_u32,
                    )
                    hi_sb0 = cute.arch.shuffle_sync(hi_byte, Int32(0)) & Uint32(0xFF)
                    hi_sb1 = cute.arch.shuffle_sync(hi_byte, Int32(8)) & Uint32(0xFF)
                    hi_sb2 = cute.arch.shuffle_sync(hi_byte, Int32(16)) & Uint32(0xFF)
                    hi_sb3 = cute.arch.shuffle_sync(hi_byte, Int32(24)) & Uint32(0xFF)
                    scale_col_word = h512 * Int32(4) + quarter
                    if lane == Int32(0):
                        st_global_u32(
                            scale_addr + (Int64(tok) * Int64(scale_words_per_row) + Int64(scale_col_word)) * Int64(4),
                            hi_sb0
                            | (hi_sb1 << Uint32(8))
                            | (hi_sb2 << Uint32(16))
                            | (hi_sb3 << Uint32(24)),
                        )
                    if cutlass.const_expr(self._rp2_mode):
                        dq0, dq1, dq2, dq3 = cvt_e4m3x4_to_f32x4(hi_u32)
                        lo0 = values4[0] - dq0 * rp2_scale
                        lo1 = values4[1] - dq1 * rp2_scale
                        lo2 = values4[2] - dq2 * rp2_scale
                        lo3 = values4[3] - dq3 * rp2_scale
                        lo_max = fmax_f32(
                            fmax_f32(fabs_f32(lo0), fabs_f32(lo1)),
                            fmax_f32(fabs_f32(lo2), fabs_f32(lo3)),
                        )
                        for offset in cutlass.range_constexpr(3):
                            other = cute.arch.shuffle_sync_bfly(lo_max, offset=1 << offset)
                            lo_max = fmax_f32(lo_max, other)
                        _, lo_byte = pow2_ceil_ue8m0(lo_max * cutlass.Float32(1.0 / 448.0))
                        lo_inv = ue8m0_to_output_scale(lo_byte)
                        lo_u32 = cvt_f32x4_to_e4m3x4(
                            lo0 * lo_inv,
                            lo1 * lo_inv,
                            lo2 * lo_inv,
                            lo3 * lo_inv,
                        )
                        st_global_u32(
                            packed_a_addr
                            + (Int64(tok + rp2_stride) * Int64(words_per_row) + Int64(col_word)) * Int64(4),
                            lo_u32,
                        )
                        lo_sb0 = cute.arch.shuffle_sync(lo_byte, Int32(0)) & Uint32(0xFF)
                        lo_sb1 = cute.arch.shuffle_sync(lo_byte, Int32(8)) & Uint32(0xFF)
                        lo_sb2 = cute.arch.shuffle_sync(lo_byte, Int32(16)) & Uint32(0xFF)
                        lo_sb3 = cute.arch.shuffle_sync(lo_byte, Int32(24)) & Uint32(0xFF)
                        if lane == Int32(0):
                            st_global_u32(
                                scale_addr
                                + (Int64(tok + rp2_stride) * Int64(scale_words_per_row) + Int64(scale_col_word)) * Int64(4),
                                lo_sb0
                                | (lo_sb1 << Uint32(8))
                                | (lo_sb2 << Uint32(16))
                                | (lo_sb3 << Uint32(24)),
                            )
                    cute.arch.sync_threads()
                    unit += gd

                if t_live > Int32(0):
                    topk_ids_off = _align16(scales_off + Int64(t_live) * Int64(n_groups))
                    n_topk = t_live * topk
                    topk_bytes = Int64(n_topk) * Int64(4)
                    topk_weights_off = _align16(topk_ids_off + topk_bytes)
                    tidx_i = index
                    while tidx_i < n_topk:
                        off = Int64(tidx_i) * Int64(4)
                        id_w = ld_relaxed_sys_u32(recv_slot + topk_ids_off + off)
                        w_w = ld_relaxed_sys_u32(recv_slot + topk_weights_off + off)
                        st_global_u32(topk_ids_out_addr + off, id_w)
                        st_global_u32(topk_weights_out_addr + off, w_w)
                        tidx_i += stride

                max_topk = max_tokens * topk
                mask_i = t_live * topk + index
                while mask_i < max_topk:
                    off = Int64(mask_i) * Int64(4)
                    st_global_u32(topk_ids_out_addr + off, Uint32(0xFFFFFFFF))
                    st_global_u32(topk_weights_out_addr + off, Uint32(0))
                    mask_i += stride

                fence_sc_gpu()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    last = gd == Int32(1)
                    if gd != Int32(1):
                        prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                        last = (prior + Uint32(1)) == Uint32(gd)
                        if last:
                            st_release_gpu_u32(tail_counter_ptr, Uint32(0))
                    if last:
                        fence_sc_sys()
                        st_release_sys_u64(
                            ctrl_base + Int64(CTRL15_CREDIT) + Int64(self._rank * 8),
                            seq,
                        )
                        st_release_gpu_u64(seq_ptr, seq)

    class _P8CoupledReducePeerGatherSendLaunch:
        """Fuse deterministic P8 top-k + H512 reduction with FP8 RoCE peer gather send."""

        def __init__(
            self,
            rank: int,
            topk: int,
            fp16_route_output: bool,
            inline_wait: bool,
        ) -> None:
            self._rank = int(rank)
            self._topk = int(topk)
            self._fp16_route_output = bool(fp16_route_output)
            self._inline_wait = bool(inline_wait)

        @cute.jit
        def __call__(
            self,
            route_addr: Int64,
            topk_ids_addr: Int64,
            topk_weights_addr: Int64,
            down_svh_addr: Int64,
            num_experts: Int32,
            num_valid_addr: Int64,
            static_t: Int32,
            max_tokens: Int32,
            hidden_dim: Int32,
            layer_idx: Uint32,
            send_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            stage_counter_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            grid_x: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                route_addr,
                topk_ids_addr,
                topk_weights_addr,
                down_svh_addr,
                num_experts,
                num_valid_addr,
                static_t,
                max_tokens,
                hidden_dim,
                layer_idx,
                send_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                stage_counter_ptr,
                failed_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[128, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            route_addr: Int64,
            topk_ids_addr: Int64,
            topk_weights_addr: Int64,
            down_svh_addr: Int64,
            num_experts: Int32,
            num_valid_addr: Int64,
            static_t: Int32,
            max_tokens: Int32,
            hidden_dim: Int32,
            layer_idx: Uint32,
            send_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            stage_counter_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            tid = Int32(tidx)
            bid = Int32(bidx)
            gd = Int32(gdim)
            warp = tid >> Int32(5)
            lane = tid & Int32(31)

            reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512, alignment=16)
            smem_base = shared_ptr_to_u32(reduced_ptr)

            seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
            slot = Int64(seq & Uint64(1))
            send_slot = send_base + slot * slot_bytes

            if cutlass.const_expr(self._inline_wait):
                if tid == Int32(0):
                    abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                    if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif ld_acquire_sys_u64(abort_addr) != Uint64(0):
                        _record_error(
                            ctrl_base,
                            poison_ptr,
                            seq,
                            Uint32(self._rank),
                            Uint32(0),
                            Uint32(ERROR_KIND_PROXY_ABORT),
                        )
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif seq > Uint64(ROCE_SLOTS):
                        st = spin_ge_or_abort_sys_u64(
                            ctrl_base + Int64(CTRL15_PIPE_DONE),
                            seq - Uint64(ROCE_SLOTS),
                            abort_addr,
                            spin_limit,
                            poll_backoff_ns,
                        )
                        if st != Uint32(0):
                            ek = Uint32(ERROR_KIND_TIMEOUT)
                            if st == Uint32(2):
                                ek = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(
                                ctrl_base, poison_ptr, seq, Uint32(self._rank), Uint32(0), ek
                            )
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                    else:
                        st_release_gpu_u64(failed_ptr, Uint64(0))
                cute.arch.sync_threads()

            if ld_relaxed_gpu_u64(failed_ptr) == Uint64(0):
              if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                t_live = _read_t_live(num_valid_addr, static_t, max_tokens)
                if bid == Int32(0):
                    if tid == Int32(0):
                        _write_header(
                            send_slot,
                            seq,
                            layer_idx,
                            t_live,
                            Uint32(0),
                            Uint32(PAYLOAD_FORMAT_FP8_E4M3_UE8M0),
                            Uint32(hidden_dim),
                            Uint32(0),
                        )

                hidden_off = Int64(PACKET_HEADER_BYTES)
                hidden_bytes = Int64(t_live) * Int64(hidden_dim)
                scales_off = _align16(hidden_off + hidden_bytes)
                n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
                live_nbytes = Int64(PACKET_HEADER_BYTES)
                if t_live > Int32(0):
                    live_nbytes = _align16(scales_off + Int64(t_live) * Int64(n_groups))

                h512_per_row = hidden_dim >> Int32(9)
                total_units = t_live * h512_per_row
                elem_bytes = Int64(2) if cutlass.const_expr(self._fp16_route_output) else Int64(4)
                r_stride_bytes = Int64(hidden_dim) * elem_bytes
                zero = Float32(0.0)
                c4_bytes = lane << Int32(4)

                unit = bid
                while unit < total_units:
                    tok = Int32(0)
                    block = Int32(0)
                    if h512_per_row == Int32(8):
                        tok = unit >> Int32(3)
                        block = unit & Int32(7)
                    elif h512_per_row == Int32(10):
                        tok = ((Int64(unit) * Int64(0xCCCCCCCD)) >> Int64(35)).to(Int32)
                        block = unit - tok * Int32(10)
                    else:
                        tok = unit // h512_per_row
                        block = unit - tok * h512_per_row
                    out_block_col = block * Int32(512)
                    col = out_block_col + warp * Int32(128) + (lane << Int32(2))
                    row0 = Int64(tok) * Int64(self._topk)
                    r_ptr0 = route_addr + (row0 * Int64(hidden_dim) + Int64(col)) * elem_bytes

                    a0 = zero
                    a1 = zero
                    a2 = zero
                    a3 = zero
                    for k in cutlass.range_constexpr(self._topk):
                        idx_k = row0 + Int64(k)
                        eid = ld_global_i32(topk_ids_addr + idx_k * Int64(4))
                        wk = ld_global_f32(topk_weights_addr + idx_k * Int64(4))
                        if eid < Int32(0) or eid >= num_experts:
                            wk = zero
                        if wk != zero:
                            rk_ptr = r_ptr0 + Int64(k) * r_stride_bytes
                            if cutlass.const_expr(self._fp16_route_output):
                                p0, p1 = _p8_ld_global_cs_v2_u32(rk_ptr)
                                x0, x1, x2, x3 = _p8_unpack_f16x4_to_f32x4(p0, p1)
                            else:
                                x0, x1, x2, x3 = _p8_ld_global_cs_v4_f32(rk_ptr)
                            a0 += wk * x0
                            a1 += wk * x1
                            a2 += wk * x2
                            a3 += wk * x3

                    if cutlass.const_expr(self._fp16_route_output):
                        svh0, svh1, svh2, svh3 = _p8_ld_global_nc_f16x4_to_f32x4(
                            down_svh_addr + Int64(col) * Int64(2)
                        )
                        a0, a1, a2, a3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                        a0 = _p8_mul_rn_f32(a0, svh0)
                        a1 = _p8_mul_rn_f32(a1, svh1)
                        a2 = _p8_mul_rn_f32(a2, svh2)
                        a3 = _p8_mul_rn_f32(a3, svh3)

                    h0, h1, h2, h3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                    local = warp * Int32(128) + (lane << Int32(2))
                    st_shared_v4_f32(smem_base + (local << Int32(2)), h0, h1, h2, h3)
                    cute.arch.sync_threads()

                    x0_0, x0_1, x0_2, x0_3 = _p8_ld_shared_v4_f32(smem_base + c4_bytes)
                    x1_0, x1_1, x1_2, x1_3 = _p8_ld_shared_v4_f32(smem_base + Int32(512) + c4_bytes)
                    x2_0, x2_1, x2_2, x2_3 = _p8_ld_shared_v4_f32(smem_base + Int32(1024) + c4_bytes)
                    x3_0, x3_1, x3_2, x3_3 = _p8_ld_shared_v4_f32(smem_base + Int32(1536) + c4_bytes)

                    half = Float32(0.5)
                    y0 = half * (x0_0 + x1_0 + x2_0 + x3_0)
                    y1 = half * (x0_1 + x1_1 + x2_1 + x3_1)
                    y2 = half * (x0_2 + x1_2 + x2_2 + x3_2)
                    y3 = half * (x0_3 + x1_3 + x2_3 + x3_3)
                    if warp == Int32(1):
                        y0 = half * (x0_0 - x1_0 + x2_0 - x3_0)
                        y1 = half * (x0_1 - x1_1 + x2_1 - x3_1)
                        y2 = half * (x0_2 - x1_2 + x2_2 - x3_2)
                        y3 = half * (x0_3 - x1_3 + x2_3 - x3_3)
                    elif warp == Int32(2):
                        y0 = half * (x0_0 + x1_0 - x2_0 - x3_0)
                        y1 = half * (x0_1 + x1_1 - x2_1 - x3_1)
                        y2 = half * (x0_2 + x1_2 - x2_2 - x3_2)
                        y3 = half * (x0_3 + x1_3 - x2_3 - x3_3)
                    elif warp == Int32(3):
                        y0 = half * (x0_0 - x1_0 - x2_0 + x3_0)
                        y1 = half * (x0_1 - x1_1 - x2_1 + x3_1)
                        y2 = half * (x0_2 - x1_2 - x2_2 + x3_2)
                        y3 = half * (x0_3 - x1_3 - x2_3 + x3_3)

                    # Round through BF16 in registers for bit-exact parity with unfused
                    # P8CoupledTopKSumKernel (BF16 output) + peer_gather_send (BF16->FP8).
                    b01 = pack_f32x2_to_bf16x2(y0, y1)
                    b23 = pack_f32x2_to_bf16x2(y2, y3)
                    r0, r1 = unpack_bf16x2(b01)
                    r2, r3 = unpack_bf16x2(b23)
                    amax = f32_max(
                        f32_max(f32_abs(r0), f32_abs(r1)),
                        f32_max(f32_abs(r2), f32_abs(r3)),
                    )
                    amax = f32_max(amax, shfl_bfly_f32(amax, Int32(1)))
                    amax = f32_max(amax, shfl_bfly_f32(amax, Int32(2)))
                    amax = f32_max(amax, shfl_bfly_f32(amax, Int32(4)))
                    scale_byte, inv_scale = _ue8m0_from_amax(amax)
                    e01 = scale_bf16x2_to_e4m3x2(b01, inv_scale)
                    e23 = scale_bf16x2_to_e4m3x2(b23, inv_scale)
                    st_global_u32(
                        send_slot + hidden_off + Int64(tok) * Int64(hidden_dim) + Int64(col),
                        e01 | (e23 << Uint32(16)),
                    )
                    sb0 = shfl_idx_u32(scale_byte, Int32(0)) & Uint32(0xFF)
                    sb1 = shfl_idx_u32(scale_byte, Int32(8)) & Uint32(0xFF)
                    sb2 = shfl_idx_u32(scale_byte, Int32(16)) & Uint32(0xFF)
                    sb3 = shfl_idx_u32(scale_byte, Int32(24)) & Uint32(0xFF)
                    if lane == Int32(0):
                        s_col = block * Int32(16) + warp * Int32(4)
                        st_global_u32(
                            send_slot + scales_off + Int64(tok * n_groups + s_col),
                            sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24)),
                        )
                    cute.arch.sync_threads()
                    unit += gd

                fence_sc_sys()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    last = gd == Int32(1)
                    if gd != Int32(1):
                        prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, Uint32(1))
                        last = (prior + Uint32(1)) == Uint32(gd)
                        if last:
                            st_release_gpu_u32(stage_counter_ptr, Uint32(0))
                    if last:
                        st_relaxed_sys_u32(ctrl_base + Int64(CTRL16_HUB_RANK), Uint32(0))
                        st_relaxed_sys_u64(
                            ctrl_base
                            + Int64(CTRL16_PEER_OFFSET)
                            + (slot * Int64(ROCE_MAX_PEERS)) * Int64(8),
                            Uint64(0),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base
                            + Int64(CTRL16_PEER_NBYTES)
                            + (slot * Int64(ROCE_MAX_PEERS)) * Int64(4),
                            Uint32(live_nbytes),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL15_SLOT_NBYTES) + slot * Int64(4),
                            Uint32(live_nbytes),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL15_SLOT_KIND) + slot * Int64(4),
                            Uint32(KIND_HUB_SPOKE_GATHER),
                        )
                        fence_sc_sys()
                        st_release_sys_u64(ctrl_base + Int64(CTRL15_SEQ), seq)
                        st_release_gpu_u64(seq_ptr, seq)

    return c, _PeerRecvP8PrepackLaunch, _P8CoupledReducePeerGatherSendLaunch


@dataclass(frozen=True)
class P8FusedLaunchers:
    """Compiled fused peer wire <-> TrellisMX P8 CuTe launchers."""

    peer_recv_p8_rp2_single: Callable[..., None]
    peer_recv_p8_rp2_multi: Callable[..., None]
    peer_recv_p8_1plane_single: Callable[..., None]
    peer_recv_p8_1plane_multi: Callable[..., None]
    peer_gather_p8_fp32_single: Callable[..., None]
    peer_gather_p8_fp32_multi: Callable[..., None]
    peer_gather_p8_fp16_single: Callable[..., None]
    peer_gather_p8_fp16_multi: Callable[..., None]

    @property
    def __b12x_dependencies__(self) -> tuple[object, ...]:
        return (
            self.peer_recv_p8_rp2_single,
            self.peer_recv_p8_rp2_multi,
            self.peer_recv_p8_1plane_single,
            self.peer_recv_p8_1plane_multi,
            self.peer_gather_p8_fp32_single,
            self.peer_gather_p8_fp32_multi,
            self.peer_gather_p8_fp16_single,
            self.peer_gather_p8_fp16_multi,
        )


def _p8_fused_key(
    world_size: int,
    rank: int,
    hca_count: int,
    topk: int,
    device_index: int,
) -> tuple[object, ...]:
    return (int(world_size), int(rank), int(hca_count), int(topk), int(device_index))


def is_p8_fused_launcher_prepared(
    world_size: int,
    rank: int,
    hca_count: int,
    topk: int,
    device_index: int,
) -> bool:
    return _p8_fused_key(world_size, rank, hca_count, topk, device_index) in _PREPARED_P8_FUSED_LAUNCHERS


def get_p8_fused_launchers(
    world_size: int,
    rank: int,
    hca_count: int,
    topk: int,
    device_index: int,
) -> P8FusedLaunchers:
    """Compile and return fused peer-side FP8 RoCE <-> P8 CuTe launchers."""
    if not (2 <= int(world_size) <= ROCE_MAX_PEERS):
        raise ValueError(f"world_size must be in 2..{ROCE_MAX_PEERS}, got {world_size}")
    if not (1 <= int(rank) < int(world_size)):
        raise ValueError(f"fused P8 peer launchers require non-hub rank, got {rank}")
    if not (1 <= int(hca_count) <= ROCE_MAX_RAILS):
        raise ValueError(f"hca_count must be in 1..{ROCE_MAX_RAILS}, got {hca_count}")
    if int(topk) <= 0:
        raise ValueError(f"topk must be positive, got {topk}")

    c, RecvLaunch, GatherLaunch = _build_p8_fused_launch_classes()
    KernelCompileSpec = c["KernelCompileSpec"]
    b12x_compile = c["b12x_compile"]
    attach_programs = c["attach_programs"]
    raise_if_frozen = c["raise_if_kernel_resolution_frozen"]
    current_cuda_stream = c["current_cuda_stream"]
    require_min_compute_sms = c["require_min_compute_sms"]

    cache_key = (
        int(world_size),
        int(rank),
        int(hca_count),
        int(topk),
        P8_FUSED_WIRE_COMPILE_VERSION,
    )
    stream = current_cuda_stream()

    def _compile(tag: str, launch_obj, *sample_args):
        raise_if_frozen("cute.compile", target=launch_obj, cache_key=(tag, *cache_key))
        raw = b12x_compile(
            launch_obj,
            *sample_args,
            stream,
            compile_spec=KernelCompileSpec.from_key(
                f"comm.roce.hub_spoke.p8_fused.{tag}", ROCE_ABI_VERSION_16, cache_key
            ),
        )

        def _wrap(*args, grid_x: int = 1):
            launch_stream = current_cuda_stream()
            if not tag.endswith("_multi"):
                require_min_compute_sms(int(grid_x), stream=launch_stream, owner=f"RoCE hub-spoke {tag}")
            raw(*args, launch_stream)

        return attach_programs(_wrap, raw)

    recv_sample = (16, 16, 16, 16, 16, 16, 0, 1, 512, int(topk), 16, 16, 16, 4096, 16, 16, 16, 16, 16, 1, 0)
    rp2_s = _compile("recv_rp2_single", RecvLaunch(rank, hca_count, True, True), *recv_sample, 1)
    rp2_m = _compile("recv_rp2_multi", RecvLaunch(rank, hca_count, True, False), *recv_sample, 2)
    p1_s = _compile("recv_1plane_single", RecvLaunch(rank, hca_count, False, True), *recv_sample, 1)
    p1_m = _compile("recv_1plane_multi", RecvLaunch(rank, hca_count, False, False), *recv_sample, 2)

    gather_sample = (16, 16, 16, 16, 128, 0, 1, 1, 512, 0, 16, 16, 4096, 16, 16, 16, 16, 1, 0)
    g32_s = _compile("gather_fp32_single", GatherLaunch(rank, topk, False, True), *gather_sample, 1)
    g32_m = _compile("gather_fp32_multi", GatherLaunch(rank, topk, False, False), *gather_sample, 2)
    g16_s = _compile("gather_fp16_single", GatherLaunch(rank, topk, True, True), *gather_sample, 1)
    g16_m = _compile("gather_fp16_multi", GatherLaunch(rank, topk, True, False), *gather_sample, 2)

    bundle = P8FusedLaunchers(
        peer_recv_p8_rp2_single=lambda *args: rp2_s(*args, 1, grid_x=1),
        peer_recv_p8_rp2_multi=lambda *args, grid_x=2: rp2_m(*args, int(grid_x), grid_x=int(grid_x)),
        peer_recv_p8_1plane_single=lambda *args: p1_s(*args, 1, grid_x=1),
        peer_recv_p8_1plane_multi=lambda *args, grid_x=2: p1_m(*args, int(grid_x), grid_x=int(grid_x)),
        peer_gather_p8_fp32_single=lambda *args: g32_s(*args, 1, grid_x=1),
        peer_gather_p8_fp32_multi=lambda *args, grid_x=2: g32_m(*args, int(grid_x), grid_x=int(grid_x)),
        peer_gather_p8_fp16_single=lambda *args: g16_s(*args, 1, grid_x=1),
        peer_gather_p8_fp16_multi=lambda *args, grid_x=2: g16_m(*args, int(grid_x), grid_x=int(grid_x)),
    )
    _PREPARED_P8_FUSED_LAUNCHERS.add(
        _p8_fused_key(world_size, rank, hca_count, topk, device_index)
    )
    return bundle


__all__ = [
    "P8_FUSED_WIRE_COMPILE_VERSION",
    "P8FusedLaunchers",
    "get_p8_fused_launchers",
    "is_p8_fused_launcher_prepared",
]
