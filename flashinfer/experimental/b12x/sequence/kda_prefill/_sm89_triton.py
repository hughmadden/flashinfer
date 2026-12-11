"""Native Triton chunked KDA prefill fallback for pre-Hopper (SM89) GPUs.

The CuTe DSL delta-prefill pipeline in ``sequence._shared.delta_prefill`` uses
Hopper/Blackwell TMA bulk transfers and SM90+ mbarrier/wgmma facilities. On
Ada (SM89) devices, this module implements the identical planned ``kda_prefill``
and ``kda_prefill.segment`` contracts using a chunked WY Triton kernel with
static-grid, capture-safe launches and ``PreparationSession`` precompilation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.device_constants import allocate_constant, copy_to_device_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import materialize_scratch_view
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    current_plan,
    current_prepared_state,
)
from b12x.preparation.types import _owned_tensor_nbytes
from .._shared.kda_math import KDA_HEAD_DIM
from . import _impl, _tuning

_LOG2E = tl.constexpr(1.4426950408889634)
_CHUNK_TOKENS = 16
_BV = 32
_NUM_V_TILES = KDA_HEAD_DIM // _BV
_PARAMETER_FIELDS = frozenset(("a_log_dtype", "dt_bias_dtype", "state_indices_dtype"))


@dataclass(frozen=True)
class _CompilePointer:
    dtype: torch.dtype
    alignment: int

    def data_ptr(self) -> int:
        return self.alignment


@triton.jit(do_not_specialize=["lower_bound", "scale", "eps"])
def _store_scalars_kernel(scalars_ptr, lower_bound, scale, eps):
    tl.store(scalars_ptr + 0, lower_bound.to(tl.float32))
    tl.store(scalars_ptr + 1, scale.to(tl.float32))
    tl.store(scalars_ptr + 2, eps.to(tl.float32))


@triton.jit(
    do_not_specialize=[
        "q_stride_t",
        "k_stride_t",
        "v_stride_t",
        "g_stride_t",
        "beta_stride_t",
        "beta_stride_h",
        "o_stride_t",
        "state_stride_slot",
        "final_idx_stride",
        "lower_bound",
        "scale",
        "eps",
    ]
)
def _kda_prefill_sm89_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,
    cu_seqlens_ptr,
    init_idx_ptr,
    final_idx_ptr,
    ckpt_idx_ptr,
    ckpt_offsets_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    out_ptr,
    scalars_ptr,
    q_stride_t,
    k_stride_t,
    v_stride_t,
    g_stride_t,
    beta_stride_t,
    beta_stride_h,
    o_stride_t,
    state_stride_slot,
    final_idx_stride,
    lower_bound,
    scale,
    eps,
    HEADS: tl.constexpr,
    BV: tl.constexpr,
    QK_L2NORM: tl.constexpr,
    CHECKPOINT_EXPORT: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_STATE_INDEX: tl.constexpr,
    ZERO_V: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    READ_SCALARS_FROM_PTR: tl.constexpr,
):
    pid_hv = tl.program_id(0)
    seq_idx = tl.program_id(1)
    num_v_tiles: tl.constexpr = 128 // BV
    head = pid_hv // num_v_tiles
    v_tile = pid_hv % num_v_tiles
    v_base = v_tile * BV

    live_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if seq_idx >= live_seqs:
        return

    live_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    seq_start = tl.load(cu_seqlens_ptr + seq_idx).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + seq_idx + 1).to(tl.int32)
    seq_end = tl.minimum(seq_end, live_tokens)
    length = tl.maximum(seq_end - seq_start, 0)

    init_slot = tl.load(init_idx_ptr + seq_idx).to(tl.int64)
    final_slot = tl.load(final_idx_ptr + seq_idx.to(tl.int64) * final_idx_stride).to(
        tl.int64
    )
    ckpt_slot = tl.zeros((), dtype=tl.int64)
    ckpt_offset = tl.zeros((), dtype=tl.int32)
    if CHECKPOINT_EXPORT:
        ckpt_slot = tl.load(ckpt_idx_ptr + seq_idx).to(tl.int64)
        ckpt_offset = tl.load(ckpt_offsets_ptr + seq_idx).to(tl.int32)

    head_i64 = head.to(tl.int64)
    v_offs = v_base + tl.arange(0, BV)
    k_offs = tl.arange(0, 128)
    v_offs_i64 = v_offs.to(tl.int64)
    k_offs_i64 = k_offs.to(tl.int64)
    state_inner_offs = head_i64 * 16384 + v_offs_i64[:, None] * 128 + k_offs_i64[None, :]

    if HAS_NULL_SLOT:
        if init_slot == NULL_STATE_INDEX:
            state = tl.zeros((BV, 128), dtype=tl.float32)
        else:
            state = tl.load(
                state_ptr + init_slot * state_stride_slot + state_inner_offs
            ).to(tl.float32)
    else:
        state = tl.load(
            state_ptr + init_slot * state_stride_slot + state_inner_offs
        ).to(tl.float32)

    if READ_SCALARS_FROM_PTR:
        lb = tl.load(scalars_ptr + 0).to(tl.float32)
        sc = tl.load(scalars_ptr + 1).to(tl.float32)
        ep = tl.load(scalars_ptr + 2).to(tl.float32)
    else:
        lb = lower_bound.to(tl.float32)
        sc = scale.to(tl.float32)
        ep = eps.to(tl.float32)

    gate_scale = (lb * _LOG2E).to(tl.float32)
    a_log = tl.load(a_log_ptr + head_i64).to(tl.float32)
    rate = tl.exp(a_log)
    bias = tl.load(dt_bias_ptr + head_i64 * 128 + k_offs_i64).to(tl.float32)

    c_offs = tl.arange(0, 16)
    strict_lower = c_offs[:, None] > c_offs[None, :]
    lower_eq = c_offs[:, None] >= c_offs[None, :]
    eye = tl.where(c_offs[:, None] == c_offs[None, :], 1.0, 0.0).to(tl.float32)

    num_chunks = (length + 15) // 16
    for chunk_idx in range(0, num_chunks):
        chunk_start = chunk_idx * 16
        local_pos = chunk_start + c_offs
        valid = local_pos < length
        tok = (seq_start + local_pos).to(tl.int64)
        valid_2d = valid[:, None]

        k_c = tl.load(
            k_ptr + tok[:, None] * k_stride_t + head_i64 * 128 + k_offs_i64[None, :],
            mask=valid_2d,
            other=0.0,
        ).to(tl.float32)
        g_raw = tl.load(
            g_ptr + tok[:, None] * g_stride_t + head_i64 * 128 + k_offs_i64[None, :],
            mask=valid_2d,
            other=0.0,
        ).to(tl.float32)
        beta_raw = tl.load(
            beta_ptr + tok * beta_stride_t + head_i64 * beta_stride_h,
            mask=valid,
            other=0.0,
        ).to(tl.float32)

        g_log2 = gate_scale * tl.sigmoid(rate * (g_raw + bias[None, :]))
        g_log2 = tl.where(valid_2d, g_log2, 0.0)
        g_cum = tl.cumsum(g_log2, axis=0)
        g_last = tl.sum(g_log2, axis=0)
        beta = tl.where(valid, tl.sigmoid(beta_raw), 0.0)

        if QK_L2NORM:
            k_c = k_c * tl.rsqrt(tl.sum(k_c * k_c, axis=1)[:, None] + ep)
            k_c = tl.where(valid_2d, k_c, 0.0)

        lam = tl.exp2(g_cum)
        lam_inv = tl.exp2(-g_cum)
        lam_c = tl.exp2(g_last)
        lam_r = tl.exp2(g_last[None, :] - g_cum)

        k_tilde = k_c * lam
        k_inv = k_c * lam_inv
        k_r = k_c * lam_r

        kk = tl.dot(k_tilde, tl.trans(k_inv), input_precision="ieee")
        L = tl.where(strict_lower, kk, 0.0) * beta[:, None]

        # Exact inverse of (I + L) for strictly lower-triangular 16x16 L (L^16 = 0).
        P = eye - L
        L2 = tl.dot(L, L, input_precision="ieee")
        P = P + tl.dot(L2, P, input_precision="ieee")
        L4 = tl.dot(L2, L2, input_precision="ieee")
        P = P + tl.dot(L4, P, input_precision="ieee")
        L8 = tl.dot(L4, L4, input_precision="ieee")
        INV = P + tl.dot(L8, P, input_precision="ieee")

        if ZERO_V:
            v_c = tl.zeros((16, BV), dtype=tl.float32)
        else:
            v_c = tl.load(
                v_ptr
                + tok[:, None] * v_stride_t
                + head_i64 * 128
                + v_offs_i64[None, :],
                mask=valid_2d,
                other=0.0,
            ).to(tl.float32)

        kS = tl.dot(k_tilde, tl.trans(state), input_precision="ieee")
        v_prime = (v_c - kS) * beta[:, None]
        U = tl.dot(INV, v_prime, input_precision="ieee")

        if WRITE_OUT:
            q_c = tl.load(
                q_ptr
                + tok[:, None] * q_stride_t
                + head_i64 * 128
                + k_offs_i64[None, :],
                mask=valid_2d,
                other=0.0,
            ).to(tl.float32)
            if QK_L2NORM:
                q_c = q_c * tl.rsqrt(tl.sum(q_c * q_c, axis=1)[:, None] + ep)
                q_c = tl.where(valid_2d, q_c, 0.0)
            q_tilde = q_c * lam * sc
            qS = tl.dot(q_tilde, tl.trans(state), input_precision="ieee")
            qk = tl.dot(q_tilde, tl.trans(k_inv), input_precision="ieee")
            Mqk = tl.where(lower_eq, qk, 0.0)
            out_c = qS + tl.dot(Mqk, U, input_precision="ieee")
            tl.store(
                out_ptr
                + tok[:, None] * o_stride_t
                + head_i64 * 128
                + v_offs_i64[None, :],
                out_c.to(tl.bfloat16),
                mask=valid_2d,
            )

        state = state * lam_c[None, :] + tl.dot(tl.trans(U), k_r, input_precision="ieee")

        chunk_end = chunk_start + 16
        if CHECKPOINT_EXPORT:
            if (ckpt_offset > 0) & (chunk_end == ckpt_offset) & (ckpt_offset <= length):
                if HAS_NULL_SLOT:
                    if ckpt_slot != NULL_STATE_INDEX:
                        tl.store(
                            state_ptr + ckpt_slot * state_stride_slot + state_inner_offs,
                            state,
                        )
                else:
                    tl.store(
                        state_ptr + ckpt_slot * state_stride_slot + state_inner_offs,
                        state,
                    )

    if HAS_NULL_SLOT:
        if final_slot != NULL_STATE_INDEX:
            tl.store(
                state_ptr + final_slot * state_stride_slot + state_inner_offs,
                state,
            )
    else:
        tl.store(
            state_ptr + final_slot * state_stride_slot + state_inner_offs,
            state,
        )


def _warmup_kda_kernel(
    query: _tuning.KdaPrefillQuery,
    *,
    checkpoint_export: bool,
    zero_v: bool,
    write_out: bool,
    read_scalars_from_ptr: bool,
):
    a_log_dtype = getattr(torch, query.a_log_dtype)
    dt_bias_dtype = getattr(torch, query.dt_bias_dtype)
    idx_dtype = getattr(torch, query.state_indices_dtype)
    has_null = query.null_state_index is not None
    null_index = -1 if query.null_state_index is None else int(query.null_state_index)

    p_bf16_16 = _CompilePointer(torch.bfloat16, 16)
    p_bf16_2 = _CompilePointer(torch.bfloat16, 2)
    p_a_log = _CompilePointer(a_log_dtype, a_log_dtype.itemsize)
    p_dt_bias = _CompilePointer(dt_bias_dtype, 16)
    p_state = _CompilePointer(torch.float32, 16)
    p_i32 = _CompilePointer(torch.int32, 4)
    p_idx = _CompilePointer(idx_dtype, idx_dtype.itemsize)
    p_scalars = _CompilePointer(torch.float32, 4)

    return _kda_prefill_sm89_kernel.warmup(
        p_bf16_16,  # q
        p_bf16_16,  # k
        p_bf16_16,  # v
        p_bf16_16,  # raw_g
        p_bf16_2,  # raw_beta
        p_a_log,  # A_log
        p_dt_bias,  # dt_bias
        p_state,  # recurrent_state
        p_i32,  # cu_seqlens
        p_idx,  # initial_state_indices
        p_idx,  # final_state_indices
        p_idx,  # checkpoint_state_indices
        p_i32,  # checkpoint_offsets
        p_i32,  # num_seqs
        p_i32,  # num_tokens
        p_bf16_16,  # output
        p_scalars,  # scalars_ptr
        query.heads * KDA_HEAD_DIM,  # q_stride_t
        query.heads * KDA_HEAD_DIM,  # k_stride_t
        query.heads * KDA_HEAD_DIM,  # v_stride_t
        query.heads * KDA_HEAD_DIM,  # g_stride_t
        query.heads,  # beta_stride_t
        1,  # beta_stride_h
        query.heads * KDA_HEAD_DIM,  # o_stride_t
        query.heads * KDA_HEAD_DIM * KDA_HEAD_DIM,  # state_stride_slot
        1,  # final_idx_stride
        -5.0,  # lower_bound
        KDA_HEAD_DIM**-0.5,  # scale
        1e-6,  # eps
        HEADS=query.heads,
        BV=_BV,
        QK_L2NORM=bool(query.qk_l2norm),
        CHECKPOINT_EXPORT=bool(checkpoint_export),
        HAS_NULL_SLOT=bool(has_null),
        NULL_STATE_INDEX=int(null_index),
        ZERO_V=bool(zero_v),
        WRITE_OUT=bool(write_out),
        READ_SCALARS_FROM_PTR=bool(read_scalars_from_ptr),
        num_warps=4,
        num_stages=2,
        grid=(query.heads * _NUM_V_TILES, query.max_seqs, 1),
    )


def _launch_kda_kernel(
    prog,
    binding: _impl.Binding,
    *,
    q_tensor: torch.Tensor,
    k_tensor: torch.Tensor,
    scalars_tensor: torch.Tensor,
    lower_bound: float,
    scale: float,
    eps: float,
    checkpoint_export: bool,
    zero_v: bool,
    write_out: bool,
    read_scalars_from_ptr: bool,
    grid_seqs: int,
) -> None:
    caps = binding._state.caps
    has_null = caps.null_state_index is not None
    null_index = -1 if caps.null_state_index is None else int(caps.null_state_index)
    if grid_seqs <= 0:
        return
    with torch.cuda.device(caps.device):
        prog[(caps.heads * _NUM_V_TILES, grid_seqs, 1)](
            q_tensor,
            k_tensor,
            binding.v,
            binding.raw_g,
            binding.raw_beta,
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
            scalars_tensor,
            int(q_tensor.stride(0)),
            int(k_tensor.stride(0)),
            int(binding.v.stride(0)),
            int(binding.raw_g.stride(0)),
            int(binding.raw_beta.stride(0)),
            int(binding.raw_beta.stride(1)),
            int(binding.output.stride(0)),
            int(binding.recurrent_state.stride(0)),
            int(binding.final_state_indices.stride(0)),
            float(lower_bound),
            float(scale),
            float(eps),
            caps.heads,
            _BV,
            bool(caps.qk_l2norm),
            bool(checkpoint_export),
            bool(has_null),
            int(null_index),
            bool(zero_v),
            bool(write_out),
            bool(read_scalars_from_ptr),
        )


@program_cache(scope="preparation")
def compile_sm89_prefill(
    query_payload: Mapping[str, object],
    config_payload: Mapping[str, object],
    ordinal: int,
) -> tuple:
    del config_payload
    query = _tuning.KdaPrefillQuery(**dict(query_payload))
    with torch.cuda.device(ordinal):
        prog = _warmup_kda_kernel(
            query,
            checkpoint_export=bool(query.checkpoint_export),
            zero_v=False,
            write_out=True,
            read_scalars_from_ptr=False,
        )
    return (prog,)


@dataclass(frozen=True)
class _Sm89PrefillState:
    query: _tuning.KdaPrefillQuery
    layout: _impl._Layout
    programs: tuple
    parameter_dtypes: tuple

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _check(self, binding: _impl.Binding) -> None:
        if binding._state is not self.layout:
            raise ValueError("prefill binding belongs to another prepared layout")
        actual = (
            binding.A_log.dtype,
            binding.dt_bias.dtype,
            binding.initial_state_indices.dtype,
        )
        if actual != self.parameter_dtypes:
            raise ValueError("prefill parameter/index dtypes differ from preparation")

    def bind(self, **kwargs) -> _impl.Binding:
        binding = _impl._bind(self.layout, **kwargs)
        self._check(binding)
        return binding

    def run(
        self,
        binding: _impl.Binding,
        *,
        lower_bound=None,
        scale=None,
        eps=1e-6,
        max_live_tokens=None,
        max_live_seqs=None,
    ) -> torch.Tensor:
        self._check(binding)
        if lower_bound is None:
            raise TypeError("KDA prefill requires lower_bound")
        lower_bound_v, scale_v, eps_v = _impl._check_run_scalars(
            lower_bound, scale, eps
        )
        # Validate optional live-bound contract identically to the CuTe path.
        self.layout.launched_windows(max_live_tokens, max_live_seqs)
        grid_seqs = (
            binding.seq_capacity
            if max_live_seqs is None
            else min(binding.seq_capacity, int(max_live_seqs))
        )
        _launch_kda_kernel(
            self.programs[0],
            binding,
            q_tensor=binding.q,
            k_tensor=binding.k,
            scalars_tensor=binding.recurrent_state,
            lower_bound=lower_bound_v,
            scale=scale_v,
            eps=eps_v,
            checkpoint_export=bool(self.layout.caps.checkpoint_export),
            zero_v=False,
            write_out=True,
            read_scalars_from_ptr=False,
            grid_seqs=grid_seqs,
        )
        return binding.output


def make_sm89_plan(
    caps: _impl.Caps,
    *,
    invocation: Mapping[str, object],
    override: _tuning.KdaPrefillConfig | None,
) -> Plan:
    inv = FrozenMapping(invocation)
    if set(inv) - _PARAMETER_FIELDS:
        raise ValueError("unknown delta-prefill invocation metadata")
    query = _impl._query(caps, inv)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.sequence.kda_prefill._sm89_triton:compile_sm89_prefill",
                replace(query, autotune_effort="default").to_dict(),
                _tuning.TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        native_layout = _impl._materialize_layout(caps, config)
        staging = _impl.staging_memory(caps)
        return MemoryRequirements(
            scratch=native_layout.scratch_specs(),
            persistent=staging.persistent,
        )

    def materialize(selection, device):
        native_layout = _impl._materialize_layout(caps, selection.config)
        programs = compile_sm89_prefill(
            replace(query, autotune_effort="default").to_dict(),
            _tuning.TUNING.encode_config(selection.config),
            device.ordinal,
        )
        load_programs(programs)
        return _Sm89PrefillState(
            query=query,
            layout=native_layout,
            programs=programs,
            parameter_dtypes=tuple(
                getattr(torch, value)
                for value in (
                    query.a_log_dtype,
                    query.dt_bias_dtype,
                    query.state_indices_dtype,
                )
            ),
        )

    return Plan(
        contract=_tuning.TUNING,
        query=query,
        invocation=inv,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


def _segment_stash_views(
    binding: _impl.Binding,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    caps = binding._state.caps
    tokens = binding.token_capacity
    # The shared binder exposes a three-dimensional record view. The saved
    # tensors occupy aligned byte ranges in this one contiguous allocation.
    storage = binding.ws.view(-1)
    q_saved, cursor = materialize_scratch_view(
        storage,
        offset_bytes=0,
        shape=(tokens, caps.heads, KDA_HEAD_DIM),
        dtype=torch.bfloat16,
    )
    k_saved, cursor = materialize_scratch_view(
        storage,
        offset_bytes=cursor,
        shape=(tokens, caps.heads, KDA_HEAD_DIM),
        dtype=torch.bfloat16,
    )
    scalars_buf, _ = materialize_scratch_view(
        storage,
        offset_bytes=cursor,
        shape=(4,),
        dtype=torch.float32,
    )
    return q_saved, k_saved, scalars_buf


@program_cache(scope="preparation")
def compile_sm89_segment(
    query_dict: Mapping[str, object],
    config_dict: Mapping[str, object],
    ordinal: int,
) -> tuple:
    del config_dict
    query = _tuning.KdaPrefillQuery(**dict(query_dict))
    with torch.cuda.device(ordinal):
        store_scalars = _store_scalars_kernel.warmup(
            _CompilePointer(torch.float32, 4),
            -5.0,
            KDA_HEAD_DIM**-0.5,
            1e-6,
            num_warps=1,
            grid=(1, 1, 1),
        )
        transfer_prog = _warmup_kda_kernel(
            query,
            checkpoint_export=False,
            zero_v=True,
            write_out=False,
            read_scalars_from_ptr=False,
        )
        local_prog = _warmup_kda_kernel(
            query,
            checkpoint_export=bool(query.checkpoint_export),
            zero_v=False,
            write_out=True,
            read_scalars_from_ptr=False,
        )
        finalize_prog = _warmup_kda_kernel(
            query,
            checkpoint_export=bool(query.checkpoint_export),
            zero_v=False,
            write_out=True,
            read_scalars_from_ptr=True,
        )
    return (store_scalars, transfer_prog, local_prog, finalize_prog)


@dataclass(frozen=True)
class _Sm89SegmentState:
    query: _tuning.KdaPrefillQuery
    layout: _impl._Layout
    programs: tuple
    parameter_dtypes: tuple
    zero_indices: torch.Tensor
    identity_indices: torch.Tensor
    transfer_indices: torch.Tensor
    local_indices: torch.Tensor
    output_indices: torch.Tensor
    no_checkpoint_indices: torch.Tensor
    no_checkpoint_offsets: torch.Tensor

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _make_binding(
        self,
        *,
        plan,
        scratch,
        pool,
        output,
        initial_state_indices,
        final_state_indices,
        checkpoint_state_indices,
        checkpoint_offsets,
        **inputs,
    ) -> _impl.Binding:
        binding = _impl._bind(
            self.layout,
            _plan=plan,
            scratch=scratch,
            recurrent_state=pool,
            output=output,
            initial_state_indices=initial_state_indices,
            final_state_indices=final_state_indices,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_offsets=checkpoint_offsets,
            **inputs,
        )
        actual = (
            binding.A_log.dtype,
            binding.dt_bias.dtype,
            binding.initial_state_indices.dtype,
        )
        if actual != self.parameter_dtypes:
            raise ValueError(
                "KDA segment parameter/index dtypes differ from preparation"
            )
        return binding

    def summarize(
        self,
        *,
        plan,
        inputs: dict[str, torch.Tensor],
        scratch: torch.Tensor,
        pool: torch.Tensor,
        output: torch.Tensor,
        lower_bound: float,
        scale: float | None,
        eps: float,
    ) -> None:
        lower_bound_v, scale_v, eps_v = _impl._check_run_scalars(
            lower_bound, scale, eps
        )
        store_scalars, transfer_prog, local_prog, _ = self.programs
        ckpt_idx = inputs["checkpoint_state_indices"]
        ckpt_off = inputs["checkpoint_offsets"]
        base = {
            k: v
            for k, v in inputs.items()
            if k not in ("checkpoint_state_indices", "checkpoint_offsets")
        }
        transfer_binding = self._make_binding(
            plan=plan,
            scratch=scratch,
            pool=pool,
            output=output,
            initial_state_indices=self.identity_indices,
            final_state_indices=self.transfer_indices,
            checkpoint_state_indices=self.no_checkpoint_indices,
            checkpoint_offsets=self.no_checkpoint_offsets,
            **base,
        )
        local_binding = self._make_binding(
            plan=plan,
            scratch=scratch,
            pool=pool,
            output=output,
            initial_state_indices=self.zero_indices,
            final_state_indices=self.local_indices,
            checkpoint_state_indices=ckpt_idx,
            checkpoint_offsets=ckpt_off,
            **base,
        )
        q_saved, k_saved, scalars_buf = _segment_stash_views(local_binding)
        q_saved.copy_(local_binding.q)
        k_saved.copy_(local_binding.k)
        with torch.cuda.device(self.layout.caps.device):
            store_scalars[(1, 1, 1)](
                scalars_buf, float(lower_bound_v), float(scale_v), float(eps_v)
            )
        _launch_kda_kernel(
            transfer_prog,
            transfer_binding,
            q_tensor=transfer_binding.q,
            k_tensor=transfer_binding.k,
            scalars_tensor=scalars_buf,
            lower_bound=lower_bound_v,
            scale=scale_v,
            eps=eps_v,
            checkpoint_export=False,
            zero_v=True,
            write_out=False,
            read_scalars_from_ptr=False,
            grid_seqs=transfer_binding.seq_capacity,
        )
        _launch_kda_kernel(
            local_prog,
            local_binding,
            q_tensor=local_binding.q,
            k_tensor=local_binding.k,
            scalars_tensor=scalars_buf,
            lower_bound=lower_bound_v,
            scale=scale_v,
            eps=eps_v,
            checkpoint_export=bool(self.layout.caps.checkpoint_export),
            zero_v=False,
            write_out=True,
            read_scalars_from_ptr=False,
            grid_seqs=local_binding.seq_capacity,
        )

    def finalize(
        self,
        *,
        plan,
        inputs: dict[str, torch.Tensor],
        scratch: torch.Tensor,
        pool: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        _, _, _, finalize_prog = self.programs
        ckpt_idx = inputs["checkpoint_state_indices"]
        ckpt_off = inputs["checkpoint_offsets"]
        base = {
            k: v
            for k, v in inputs.items()
            if k not in ("checkpoint_state_indices", "checkpoint_offsets")
        }
        output_binding = self._make_binding(
            plan=plan,
            scratch=scratch,
            pool=pool,
            output=output,
            initial_state_indices=self.output_indices,
            final_state_indices=self.output_indices,
            checkpoint_state_indices=ckpt_idx,
            checkpoint_offsets=ckpt_off,
            **base,
        )
        q_saved, k_saved, scalars_buf = _segment_stash_views(output_binding)
        _launch_kda_kernel(
            finalize_prog,
            output_binding,
            q_tensor=q_saved,
            k_tensor=k_saved,
            scalars_tensor=scalars_buf,
            lower_bound=-5.0,
            scale=KDA_HEAD_DIM**-0.5,
            eps=1e-6,
            checkpoint_export=bool(self.layout.caps.checkpoint_export),
            zero_v=False,
            write_out=True,
            read_scalars_from_ptr=True,
            grid_seqs=output_binding.seq_capacity,
        )


def make_sm89_segment_plan(
    caps: _impl.Caps,
    *,
    invocation: Mapping[str, object],
    override: _tuning.KdaPrefillConfig | None = None,
) -> Plan:
    from ._segment import SEGMENT_TUNING, _materialize_segment_layout

    inv = FrozenMapping(invocation)
    if set(inv) - _PARAMETER_FIELDS:
        raise ValueError("unknown delta-prefill invocation metadata")
    query = _impl._query(caps, inv)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.sequence.kda_prefill._sm89_triton:compile_sm89_segment",
                FrozenMapping(replace(query, autotune_effort="default").to_dict()),
                FrozenMapping(SEGMENT_TUNING.encode_config(config)),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        layout = _materialize_segment_layout(caps, config)
        idx_dtype = getattr(torch, query.state_indices_dtype)
        m = caps.max_seqs
        required = m * (6 * idx_dtype.itemsize + torch.int32.itemsize)
        state = current_prepared_state()
        resident = (
            _owned_tensor_nbytes(
                (
                    state.zero_indices,
                    state.identity_indices,
                    state.transfer_indices,
                    state.local_indices,
                    state.output_indices,
                    state.no_checkpoint_indices,
                    state.no_checkpoint_offsets,
                )
            )
            if isinstance(state, _Sm89SegmentState)
            else 0
        )
        return MemoryRequirements(
            scratch=layout.scratch_specs(),
            persistent=(
                PersistentMemory(
                    (current_plan(), "kda-segment-indices"), required, resident
                ),
            ),
        )

    def materialize(selection, device):
        layout = _materialize_segment_layout(caps, selection.config)
        programs = compile_sm89_segment(
            FrozenMapping(replace(query, autotune_effort="default").to_dict()),
            FrozenMapping(SEGMENT_TUNING.encode_config(selection.config)),
            device.ordinal,
        )
        load_programs(programs)
        idx_dtype = getattr(torch, query.state_indices_dtype)
        dev = caps.device
        m = caps.max_seqs
        arange = torch.arange(m, dtype=idx_dtype)
        return _Sm89SegmentState(
            query=query,
            layout=layout,
            programs=programs,
            parameter_dtypes=(
                getattr(torch, query.a_log_dtype),
                getattr(torch, query.dt_bias_dtype),
                idx_dtype,
            ),
            zero_indices=allocate_constant((m,), dtype=idx_dtype, device=dev).zero_(),
            identity_indices=allocate_constant((m,), dtype=idx_dtype, device=dev).fill_(
                1
            ),
            transfer_indices=copy_to_device_constant((2 + arange).to(idx_dtype), dev),
            local_indices=copy_to_device_constant((2 + m + arange).to(idx_dtype), dev),
            output_indices=copy_to_device_constant(
                (2 + 2 * m + arange).to(idx_dtype), dev
            ),
            no_checkpoint_indices=allocate_constant(
                (m,), dtype=idx_dtype, device=dev
            ).zero_(),
            no_checkpoint_offsets=allocate_constant(
                (m,), dtype=torch.int32, device=dev
            ).zero_(),
        )

    return Plan(
        contract=SEGMENT_TUNING,
        query=query,
        invocation=inv,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


__all__ = [
    "compile_sm89_prefill",
    "compile_sm89_segment",
    "make_sm89_plan",
    "make_sm89_segment_plan",
]
