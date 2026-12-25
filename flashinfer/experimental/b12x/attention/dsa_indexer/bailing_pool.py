"""Prepared Bailing CSA C4 weighted pool production and FP8 index-query quantization.

Follows :mod:`b12x.attention.dsa_indexer.glm_pool`'s prepared lifecycle while
implementing Ling-3.3-flash's ``BailingCSAIndexer`` semantics:

- ``HADAMARD = False`` and ``WEIGHT_NORM = 1.0`` (``scores = (relu(q @ k^T) * w).sum(h)``,
  no ``1/sqrt(d)`` or ``1/64`` divisor).
- Post-pool ``LayerNorm(128, eps=1e-6)`` applied to BF16-rounded pooled keys
  before interleaved 3D Bailing MRoPE (``mrope_section=(8, 12, 12)``) on dims
  ``0..63`` using the first token's 3D position of each 4-token block.
- Sequence tail state stores both ``(key, gate)`` (``tail [slots, 2, ring, 128]``)
  and each ring slot's 3D position (``tail_positions [slots, 3, ring]``) so
  cross-step decode and chunked prefill use the exact block-start 3D position
  across multimodal boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton

from b12x._lib.compile_pool import CompileJob
from b12x._lib.compile_plan import load_programs
from b12x._lib.program_cache import program_cache
from b12x.attention.mla_mrope import apply_bailing_mrope_interleave_reference
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from . import _bailing_pool_kernels as kernels


_FP8_E4M3_MAX = 448.0
_HEAD_DIM = 128
_ROTARY_DIM = 64
_POOL_SIZE = 4
_PAGE_SIZE = 64


@dataclass(frozen=True, kw_only=True)
class PoolQuery:
    mode: str
    rows: int
    num_heads: int = 32
    requests: int = 0
    tail_capacity: int = 4
    model_block_size: int = 256
    parent_stride_pages: int = 1
    mrope_section: tuple[int, int, int] = (8, 12, 12)
    k_norm_eps: float = 1e-6
    attention_scaling: float = 1.0
    power_of_two_scale: bool = False
    k_norm_dtype: str = "bfloat16"
    strides: tuple[int, ...] = ()

    def __post_init__(self):
        if self.mode not in ("quantize", "decode", "prefill"):
            raise ValueError(f"unsupported Bailing pool mode {self.mode!r}")
        if type(self.power_of_two_scale) is not bool:
            raise TypeError("query power_of_two_scale must be a boolean")
        sec = tuple(int(v) for v in self.mrope_section)
        if len(sec) != 3 or any(v < 0 for v in sec) or sum(sec) != _ROTARY_DIM // 2:
            raise ValueError(
                f"mrope_section must be a 3-tuple summing to {_ROTARY_DIM // 2}, got {self.mrope_section!r}"
            )
        object.__setattr__(self, "mrope_section", sec)
        if self.k_norm_dtype not in ("bfloat16", "float32"):
            raise ValueError(
                f"k_norm_dtype must be 'bfloat16' or 'float32', got {self.k_norm_dtype!r}"
            )


_CONTRACT = make_fixed_contract(
    component_id="attention.dsa_indexer.bailing_pool",
    query_type=PoolQuery,
    backend="triton",
)


@dataclass(frozen=True)
class _Pointer:
    dtype: torch.dtype

    def data_ptr(self):
        return 16


def _hw_section(query: PoolQuery) -> int:
    return int(query.mrope_section[1]) + int(query.mrope_section[2])


def _quant_block_h(num_heads: int) -> int:
    return 8 if num_heads >= 8 else max(1, triton.next_power_of_2(num_heads))


def _meta(query: PoolQuery):
    return (
        _PAGE_SIZE,
        _HEAD_DIM,
        _POOL_SIZE,
        query.tail_capacity,
        _FP8_E4M3_MAX,
        _hw_section(query),
        query.power_of_two_scale,
    )


@program_cache(scope="preparation")
def compile_pool(payload, ordinal):
    query = PoolQuery(**dict(payload))
    bf16 = _Pointer(torch.bfloat16)
    fp8 = _Pointer(torch.float8_e4m3fn)
    fp32 = _Pointer(torch.float32)
    i32, i64 = _Pointer(torch.int32), _Pointer(torch.int64)
    k_norm_ptr = bf16 if query.k_norm_dtype == "bfloat16" else fp32

    with torch.cuda.device(ordinal):
        if query.mode == "quantize":
            q_stride_t, q_stride_h, pos3d_stride_0, pos3d_stride_1 = query.strides
            block_h = _quant_block_h(query.num_heads)
            return (
                kernels._bailing_quant_queries_kernel.warmup(
                    bf16,
                    i64,
                    fp32,
                    fp8,
                    fp32,
                    fp32,
                    q_stride_t,
                    q_stride_h,
                    pos3d_stride_0,
                    pos3d_stride_1,
                    query.rows,
                    query.num_heads,
                    query.attention_scaling,
                    _HEAD_DIM,
                    _FP8_E4M3_MAX,
                    _hw_section(query),
                    block_h,
                    query.power_of_two_scale,
                    num_warps=4,
                    grid=(query.rows, triton.cdiv(query.num_heads, block_h)),
                ),
            )

        pointers = (
            fp8,
            fp32,
            bf16,
            i64,
            i64,
            i32,
            bf16,
            bf16,
            bf16,
            k_norm_ptr,
            k_norm_ptr,
            fp32,
            i64,
            i64,
            i64,
        )
        page_stride, *strides = query.strides
        scalar = (
            query.k_norm_eps,
            query.attention_scaling,
            page_stride,
            query.model_block_size,
            query.parent_stride_pages,
            *strides,
        )
        if query.mode == "decode":
            return (
                kernels._bailing_decode_update_kernel.warmup(
                    *pointers,
                    *scalar,
                    *_meta(query),
                    True,
                    num_warps=4,
                    grid=(query.requests,),
                ),
            )
        pool = kernels._bailing_prefill_pool_kernel.warmup(
            *pointers,
            0,
            *scalar,
            *_meta(query),
            num_warps=4,
            grid=(query.requests, triton.cdiv(query.rows, _POOL_SIZE)),
        )
        # strides = (tail_s0, tail_s1, tail_s2, tp_s0, tp_s1, key_s0, gate_s0, ape_s0, p3d_s0, p3d_s1)
        tail = kernels._bailing_prefill_tail_kernel.warmup(
            bf16,
            i64,
            i64,
            i32,
            bf16,
            bf16,
            i64,
            i64,
            0,
            strides[0],
            strides[1],
            strides[2],
            strides[3],
            strides[4],
            strides[5],
            strides[6],
            strides[8],
            strides[9],
            _HEAD_DIM,
            query.tail_capacity,
            num_warps=4,
            grid=(query.requests,),
        )
        return pool, tail


def _check_tensors(values, device):
    require_align = device.type == "cuda"
    if any(
        value.device != device or (require_align and value.data_ptr() % 16)
        for value in values
    ):
        raise ValueError(
            "Bailing pool operands must share a device and have 16-byte-aligned addresses on CUDA"
        )


def _quant_strides(source, positions_3d):
    return (
        int(source.stride(0)),
        int(source.stride(1)),
        int(positions_3d.stride(0)),
        int(positions_3d.stride(1)),
    )


def _validate_quant(source, positions_3d, inv_freq, output, scales, weights):
    if (
        source.ndim != 3
        or source.shape[2] != _HEAD_DIM
        or source.dtype != torch.bfloat16
        or source.shape[0] <= 0
        or source.shape[1] <= 0
        or source.stride(-1) != 1
    ):
        raise ValueError(
            "Bailing index queries require nonempty BF16 [T, H, 128] contiguous along dim -1"
        )
    num_tokens, num_heads, _ = source.shape
    if (
        positions_3d.ndim != 2
        or tuple(positions_3d.shape) != (3, num_tokens)
        or positions_3d.dtype != torch.int64
    ):
        raise ValueError(f"Bailing positions_3d requires int64 [3, {num_tokens}]")
    if (
        inv_freq.ndim != 1
        or inv_freq.shape[0] != _ROTARY_DIM // 2
        or inv_freq.dtype != torch.float32
        or not inv_freq.is_contiguous()
    ):
        raise ValueError(f"Bailing inv_freq requires contiguous FP32 [{_ROTARY_DIM // 2}]")
    if (
        output.shape != source.shape
        or output.dtype != torch.float8_e4m3fn
        or not output.is_contiguous()
    ):
        raise ValueError("Bailing rotated queries require contiguous matching FP8 output")
    if any(
        t.shape != (num_tokens, num_heads)
        or t.dtype != torch.float32
        or not t.is_contiguous()
        for t in (scales, weights)
    ):
        raise ValueError("Bailing query scales and head weights require contiguous FP32 [T, H]")
    _check_tensors((source, positions_3d, inv_freq, output, scales, weights), source.device)


def _pool_strides(cache, tail, tail_positions, key, gate, ape, positions_3d):
    return (
        int(cache.stride(0)),
        *(int(s) for s in tail.stride()[:3]),
        int(tail_positions.stride(0)),
        int(tail_positions.stride(1)),
        int(key.stride(0)),
        int(gate.stride(0)),
        int(ape.stride(0)),
        int(positions_3d.stride(0)),
        int(positions_3d.stride(1)),
    )


def _validate_pool(
    cache,
    tail,
    tail_positions,
    state_slots,
    starts,
    key,
    gate,
    ape,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    slots,
    positions,
    positions_3d,
):
    if cache.ndim != 3 or cache.shape[1:] != (_PAGE_SIZE, 132) or cache.dtype != torch.uint8:
        raise ValueError("Bailing index cache requires uint8 [pages, 64, 132]")
    if cache.stride()[1:] != (132, 1) or (cache.device.type == "cuda" and cache.stride(0) % 16):
        raise ValueError(
            "Bailing index-cache pages require contiguous records and a 16-byte-aligned stride"
        )
    if (
        tail.ndim != 4
        or tail.shape[1] != 2
        or tail.shape[3] != _HEAD_DIM
        or tail.shape[2] < _POOL_SIZE
        or tail.shape[2] % _POOL_SIZE
        or tail.stride(-1) != 1
        or tail.dtype != torch.bfloat16
    ):
        raise ValueError(
            "Bailing tails require BF16 [slots, 2, ring, 128] with ring divisible by four"
        )
    if (
        tail_positions.ndim != 3
        or tail_positions.shape != (tail.shape[0], 3, tail.shape[2])
        or tail_positions.dtype != torch.int64
        or tail_positions.stride(-1) != 1
    ):
        raise ValueError(
            f"Bailing tail_positions requires int64 [{tail.shape[0]}, 3, {tail.shape[2]}] "
            "contiguous along dim -1"
        )
    if key.ndim != 2 or key.shape[1] != _HEAD_DIM or key.shape[0] <= 0:
        raise ValueError("Bailing pool keys require nonempty [rows, 128]")
    if (
        key.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or gate.shape != key.shape
    ):
        raise ValueError("Bailing pool keys and gates require matching BF16 shapes")
    if key.stride(-1) != 1 or gate.stride(-1) != 1:
        raise ValueError("Bailing pool features must be contiguous within each row")
    if ape.shape != (_POOL_SIZE, _HEAD_DIM) or ape.dtype != torch.bfloat16 or ape.stride(-1) != 1:
        raise ValueError("Bailing pool position bias requires BF16 [4, 128]")
    if (
        k_norm_weight.shape != (_HEAD_DIM,)
        or k_norm_bias.shape != (_HEAD_DIM,)
        or k_norm_weight.dtype != k_norm_bias.dtype
        or k_norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or not k_norm_weight.is_contiguous()
        or not k_norm_bias.is_contiguous()
    ):
        raise ValueError(
            "Bailing k_norm_weight and k_norm_bias require contiguous matching BF16 or FP32 [128]"
        )
    if (
        inv_freq.shape != (_ROTARY_DIM // 2,)
        or inv_freq.dtype != torch.float32
        or not inv_freq.is_contiguous()
    ):
        raise ValueError(f"Bailing inv_freq requires contiguous FP32 [{_ROTARY_DIM // 2}]")
    if (
        state_slots.ndim != 1
        or state_slots.dtype != torch.int64
        or state_slots.numel() <= 0
        or starts.shape != (state_slots.numel() + 1,)
        or starts.dtype != torch.int32
    ):
        raise ValueError(
            "Bailing pool requests require int64 state slots and int32 row boundaries"
        )
    if any(
        t.shape != (key.shape[0],) or t.dtype != torch.int64 for t in (slots, positions)
    ):
        raise ValueError("Bailing token slots and positions require int64 [rows]")
    if (
        positions_3d.ndim != 2
        or tuple(positions_3d.shape) != (3, key.shape[0])
        or positions_3d.dtype != torch.int64
    ):
        raise ValueError(f"Bailing positions_3d requires int64 [3, {key.shape[0]}]")
    if any(not t.is_contiguous() for t in (state_slots, starts, slots, positions)):
        raise ValueError("Bailing pool metadata must be contiguous")
    _check_tensors(
        (
            cache,
            tail,
            tail_positions,
            state_slots,
            starts,
            key,
            gate,
            ape,
            k_norm_weight,
            k_norm_bias,
            inv_freq,
            slots,
            positions,
            positions_3d,
        ),
        key.device,
    )


@dataclass(frozen=True)
class _State:
    query: PoolQuery
    programs: tuple

    def quantize(self, source, positions_3d, inv_freq, output, scales, weights):
        _validate_quant(source, positions_3d, inv_freq, output, scales, weights)
        q = self.query
        if (
            q.mode != "quantize"
            or source.shape[0] != q.rows
            or source.shape[1] != q.num_heads
            or _quant_strides(source, positions_3d) != q.strides
        ):
            raise ValueError("Bailing query shape or strides differ from preparation")
        block_h = _quant_block_h(q.num_heads)
        self.programs[0][(q.rows, triton.cdiv(q.num_heads, block_h), 1)](
            source,
            positions_3d,
            inv_freq,
            output,
            scales,
            weights,
            *q.strides,
            q.rows,
            q.num_heads,
            q.attention_scaling,
            _HEAD_DIM,
            _FP8_E4M3_MAX,
            _hw_section(q),
            block_h,
            q.power_of_two_scale,
        )

    def update(
        self,
        cache,
        tail,
        tail_positions,
        state_slots,
        starts,
        key,
        gate,
        ape,
        k_norm_weight,
        k_norm_bias,
        inv_freq,
        slots,
        positions,
        positions_3d,
    ):
        _validate_pool(
            cache,
            tail,
            tail_positions,
            state_slots,
            starts,
            key,
            gate,
            ape,
            k_norm_weight,
            k_norm_bias,
            inv_freq,
            slots,
            positions,
            positions_3d,
        )
        q = self.query
        k_norm_dtype = "bfloat16" if k_norm_weight.dtype == torch.bfloat16 else "float32"
        if (
            q.mode not in ("decode", "prefill")
            or key.shape[0] != q.rows
            or state_slots.numel() != q.requests
            or tail.shape[2] != q.tail_capacity
            or k_norm_dtype != q.k_norm_dtype
            or _pool_strides(
                cache, tail, tail_positions, key, gate, ape, positions_3d
            )
            != q.strides
        ):
            raise ValueError("Bailing pool shape, dtype, or strides differ from preparation")

        pointers = (
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.float32),
            tail,
            tail_positions,
            state_slots,
            starts,
            key,
            gate,
            ape,
            k_norm_weight,
            k_norm_bias,
            inv_freq,
            slots,
            positions,
            positions_3d,
        )
        page_stride, *strides = q.strides
        scalar = (
            q.k_norm_eps,
            q.attention_scaling,
            page_stride,
            q.model_block_size,
            q.parent_stride_pages,
            *strides,
        )
        if q.mode == "decode":
            self.programs[0][(q.requests, 1, 1)](*pointers, *scalar, *_meta(q), True)
        else:
            self.programs[0][(q.requests, triton.cdiv(q.rows, _POOL_SIZE), 1)](
                *pointers, 0, *scalar, *_meta(q)
            )
            self.programs[1][(q.requests, 1, 1)](
                tail,
                tail_positions,
                state_slots,
                starts,
                key,
                gate,
                positions,
                positions_3d,
                0,
                strides[0],
                strides[1],
                strides[2],
                strides[3],
                strides[4],
                strides[5],
                strides[6],
                strides[8],
                strides[9],
                _HEAD_DIM,
                q.tail_capacity,
            )


def _plan(query: PoolQuery, device: torch.device) -> Plan:
    payload = _CONTRACT.encode_query(query)
    return Plan(
        contract=_CONTRACT,
        query=query,
        invocation=FrozenMapping(),
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.attention.dsa_indexer.bailing_pool:compile_pool",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=lambda selection, detected: _State(
            query, load_programs(compile_pool(payload, detected.ordinal))
        ),
        _device=device,
    )


def plan_queries(
    source,
    positions_3d,
    inv_freq,
    output,
    scales,
    weights,
    *,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    power_of_two_scale: bool = False,
) -> Plan:
    """Declare Bailing MRoPE query rotation, FP8 quantization, and weight scaling."""
    _validate_quant(source, positions_3d, inv_freq, output, scales, weights)
    return _plan(
        PoolQuery(
            mode="quantize",
            rows=int(source.shape[0]),
            num_heads=int(source.shape[1]),
            mrope_section=mrope_section,
            attention_scaling=float(attention_scaling),
            power_of_two_scale=power_of_two_scale,
            strides=_quant_strides(source, positions_3d),
        ),
        source.device,
    )


def plan_pools(
    cache,
    tail,
    tail_positions,
    state_slots,
    starts,
    key,
    gate,
    ape,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    slots,
    positions,
    positions_3d,
    *,
    mode: str,
    model_block_size: int = 256,
    parent_stride_pages: int = 1,
    k_norm_eps: float = 1e-6,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    power_of_two_scale: bool = False,
) -> Plan:
    """Declare ordered decode or parallel prefill Bailing C4 pool production."""
    _validate_pool(
        cache,
        tail,
        tail_positions,
        state_slots,
        starts,
        key,
        gate,
        ape,
        k_norm_weight,
        k_norm_bias,
        inv_freq,
        slots,
        positions,
        positions_3d,
    )
    if mode not in ("decode", "prefill"):
        raise ValueError("Bailing pool mode must be decode or prefill")
    if (
        type(model_block_size) is not int
        or model_block_size <= 0
        or model_block_size % 256
        or type(parent_stride_pages) is not int
        or parent_stride_pages < model_block_size // 256
    ):
        raise ValueError(
            "Bailing model pages require whole C4 pages within the parent stride"
        )
    k_norm_dtype = "bfloat16" if k_norm_weight.dtype == torch.bfloat16 else "float32"
    return _plan(
        PoolQuery(
            mode=mode,
            rows=int(key.shape[0]),
            requests=int(state_slots.numel()),
            tail_capacity=int(tail.shape[2]),
            model_block_size=model_block_size,
            parent_stride_pages=parent_stride_pages,
            mrope_section=mrope_section,
            k_norm_eps=float(k_norm_eps),
            attention_scaling=float(attention_scaling),
            power_of_two_scale=power_of_two_scale,
            k_norm_dtype=k_norm_dtype,
            strides=_pool_strides(
                cache, tail, tail_positions, key, gate, ape, positions_3d
            ),
        ),
        key.device,
    )


@torch.library.custom_op(
    "b12x::bailing_index_query", mutates_args=("output", "scales", "weights")
)
def _quantize(
    source: torch.Tensor,
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    output: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    handle: int,
) -> None:
    require_prepared(
        plan_from_handle(handle), _CONTRACT.component_id, source.device
    ).quantize(source, positions_3d, inv_freq, output, scales, weights)


@_quantize.register_fake
def _fake_quantize(source, positions_3d, inv_freq, output, scales, weights, handle):
    pass


@torch.library.custom_op(
    "b12x::bailing_index_pool", mutates_args=("cache", "tail", "tail_positions")
)
def _update(
    cache: torch.Tensor,
    tail: torch.Tensor,
    tail_positions: torch.Tensor,
    state_slots: torch.Tensor,
    starts: torch.Tensor,
    key: torch.Tensor,
    gate: torch.Tensor,
    ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    positions_3d: torch.Tensor,
    handle: int,
) -> None:
    require_prepared(
        plan_from_handle(handle), _CONTRACT.component_id, key.device
    ).update(
        cache,
        tail,
        tail_positions,
        state_slots,
        starts,
        key,
        gate,
        ape,
        k_norm_weight,
        k_norm_bias,
        inv_freq,
        slots,
        positions,
        positions_3d,
    )


@_update.register_fake
def _fake_update(
    cache,
    tail,
    tail_positions,
    state_slots,
    starts,
    key,
    gate,
    ape,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    slots,
    positions,
    positions_3d,
    handle,
):
    pass


def quantize_queries(
    source, positions_3d, inv_freq, output, scales, weights, *, plan
):
    """Rotate Q dims 0..63 via Bailing MRoPE, quantize to FP8, and scale weights by row scales."""
    _quantize(source, positions_3d, inv_freq, output, scales, weights, plan.handle)


def update_pools(
    cache,
    tail,
    tail_positions,
    state_slots,
    starts,
    key,
    gate,
    ape,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    slots,
    positions,
    positions_3d,
    *,
    plan,
):
    """Update sequence tails/3D positions and write completed pools without allocating storage."""
    _update(
        cache,
        tail,
        tail_positions,
        state_slots,
        starts,
        key,
        gate,
        ape,
        k_norm_weight,
        k_norm_bias,
        inv_freq,
        slots,
        positions,
        positions_3d,
        plan.handle,
    )


def _quantize_fp8_e4m3_reference(
    x: torch.Tensor, *, power_of_two_scale: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    value = x.to(torch.float32)
    absmax = value.abs().amax(dim=-1).clamp_min(1e-4)
    if power_of_two_scale:
        scale = torch.exp2(torch.ceil(torch.log2(absmax / _FP8_E4M3_MAX)))
        quantized = (
            (value / scale.unsqueeze(-1))
            .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
    else:
        scale = (absmax.to(torch.float64) / _FP8_E4M3_MAX).to(torch.float32)
        inv_scale = (1.0 / scale.to(torch.float64)).to(torch.float32)
        quantized = (
            (value * inv_scale.unsqueeze(-1))
            .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
    return quantized, scale


def bailing_quantize_queries_reference(
    source: torch.Tensor,
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    weights: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    power_of_two_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/CUDA PyTorch reference for Bailing index-query rotation and FP8 quantization."""
    if source.ndim != 3 or source.shape[2] != _HEAD_DIM:
        raise ValueError(
            f"source must have shape [T, H, {_HEAD_DIM}], got {tuple(source.shape)}"
        )
    if weights.shape != source.shape[:2]:
        raise ValueError(
            f"weights must have shape {tuple(source.shape[:2])}, got {tuple(weights.shape)}"
        )
    q_rot, q_nope = source[..., :_ROTARY_DIM], source[..., _ROTARY_DIM:]
    q_rot_out, _ = apply_bailing_mrope_interleave_reference(
        q_rot,
        None,
        positions_3d,
        inv_freq,
        mrope_section=mrope_section,
        attention_scaling=attention_scaling,
    )
    q_full = torch.cat((q_rot_out, q_nope), dim=-1)
    q_fp8, scales = _quantize_fp8_e4m3_reference(
        q_full, power_of_two_scale=power_of_two_scale
    )
    scaled_weights = weights.to(torch.float32) * scales
    return q_fp8, scales, scaled_weights


def bailing_pool_reference(
    cache: torch.Tensor,
    tail: torch.Tensor,
    tail_positions: torch.Tensor,
    state_slots: torch.Tensor,
    starts: torch.Tensor,
    key: torch.Tensor,
    gate: torch.Tensor,
    ape: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    positions_3d: torch.Tensor,
    *,
    k_norm_eps: float = 1e-6,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    model_block_size: int = 256,
    parent_stride_pages: int = 1,
    power_of_two_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/CUDA PyTorch reference for Bailing C4 pooling, post-pool LayerNorm,
    interleaved 3D MRoPE using block-start 3D positions, and planar FP8 index-cache write."""
    _validate_pool(
        cache,
        tail,
        tail_positions,
        state_slots,
        starts,
        key,
        gate,
        ape,
        k_norm_weight,
        k_norm_bias,
        inv_freq,
        slots,
        positions,
        positions_3d,
    )
    if (
        type(model_block_size) is not int
        or model_block_size <= 0
        or model_block_size % 256
        or type(parent_stride_pages) is not int
        or parent_stride_pages < model_block_size // 256
    ):
        raise ValueError(
            "Bailing model pages require whole C4 pages within the parent stride"
        )

    out_cache = cache.clone()
    out_tail = tail.clone()
    out_tail_pos = tail_positions.clone()

    ring_cap = int(tail.shape[2])
    num_pages = int(out_cache.shape[0])
    flat_cache = out_cache.view(num_pages, _PAGE_SIZE * 132)
    keys_plane = flat_cache[:, : _PAGE_SIZE * _HEAD_DIM].view(
        num_pages, _PAGE_SIZE, _HEAD_DIM
    )
    scales_plane = flat_cache[:, _PAGE_SIZE * _HEAD_DIM :].view(torch.float32).view(
        num_pages, _PAGE_SIZE
    )

    ln_w = k_norm_weight.to(torch.float32)
    ln_b = k_norm_bias.to(torch.float32)
    ape_f32 = ape.to(torch.float32)

    for req_idx in range(int(state_slots.numel())):
        state_slot = int(state_slots[req_idx].item())
        if state_slot < 0:
            continue
        start = int(starts[req_idx].item())
        end = int(starts[req_idx + 1].item())
        for row in range(start, end):
            pos = int(positions[row].item())
            if pos < 0:
                continue
            cur_k = key[row]
            cur_g = gate[row]
            cur_p3d = positions_3d[:, row]
            main_slot = int(slots[row].item())

            if main_slot >= 0 and pos >= _POOL_SIZE - 1 and pos % _POOL_SIZE == _POOL_SIZE - 1:
                block_keys = []
                block_gates = []
                for s in range(_POOL_SIZE - 1):
                    ring_idx = (pos - _POOL_SIZE + 1 + s) % ring_cap
                    block_keys.append(out_tail[state_slot, 0, ring_idx])
                    block_gates.append(out_tail[state_slot, 1, ring_idx])
                block_keys.append(cur_k)
                block_gates.append(cur_g)

                raw_block = torch.stack(block_keys, dim=0).to(torch.float32)  # [4, 128]
                gate_block = torch.stack(block_gates, dim=0).to(torch.float32)  # [4, 128]
                probs = torch.softmax(gate_block + ape_f32, dim=0)
                pooled = (raw_block * probs).sum(dim=0).to(torch.bfloat16)

                # Post-pool LayerNorm(128, eps=1e-6) on BF16-rounded pooled vector.
                normed = F.layer_norm(
                    pooled.to(torch.float32), (_HEAD_DIM,), ln_w, ln_b, eps=k_norm_eps
                ).to(torch.bfloat16)

                # Block-start (slot 0) 3D position rotates leading dims 0..63.
                slot0_ring = (pos - _POOL_SIZE + 1) % ring_cap
                pos0_3d = out_tail_pos[state_slot, :, slot0_ring].unsqueeze(1)  # [3, 1]
                rot_part, _ = apply_bailing_mrope_interleave_reference(
                    normed[:_ROTARY_DIM].unsqueeze(0),
                    None,
                    pos0_3d,
                    inv_freq,
                    mrope_section=mrope_section,
                    attention_scaling=attention_scaling,
                )
                rotated_k = torch.cat((rot_part[0], normed[_ROTARY_DIM:]), dim=-1)
                k_fp8, k_scale = _quantize_fp8_e4m3_reference(
                    rotated_k.unsqueeze(0), power_of_two_scale=power_of_two_scale
                )

                parent_page = main_slot // model_block_size
                model_page_offset = main_slot - parent_page * model_block_size
                pool_offset = model_page_offset // _POOL_SIZE
                child_page = pool_offset // _PAGE_SIZE
                child_offset = pool_offset - child_page * _PAGE_SIZE
                cache_page = parent_page * parent_stride_pages + child_page
                keys_plane[cache_page, child_offset].copy_(k_fp8[0].view(torch.uint8))
                scales_plane[cache_page, child_offset] = k_scale[0]

            ring_slot = pos % ring_cap
            out_tail[state_slot, 0, ring_slot].copy_(cur_k)
            out_tail[state_slot, 1, ring_slot].copy_(cur_g)
            out_tail_pos[state_slot, :, ring_slot].copy_(cur_p3d)

    return out_cache, out_tail, out_tail_pos


__all__ = [
    "PoolQuery",
    "Plan",
    "plan_queries",
    "quantize_queries",
    "plan_pools",
    "update_pools",
    "bailing_pool_reference",
    "bailing_quantize_queries_reference",
]
