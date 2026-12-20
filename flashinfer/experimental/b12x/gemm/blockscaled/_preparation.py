"""Packed precision lowering with exact per-invocation native programs."""

from __future__ import annotations

import b12x._lib.dense_gemm.buffers as _module__lib_dense_gemm_buffers
import b12x._lib.dense_gemm.compile as _module__lib_dense_gemm_compile
import b12x._lib.dense_gemm.config as _module__lib_dense_gemm_config
import b12x._lib.dense_gemm.preparation as _module__lib_dense_gemm_preparation

from b12x._lib.quant.block_codec import (
    DENSE_BLOCK_CODECS,
    IQ2_CODECS,
    NRV2_DENSE_CODECS,
    NRV3_DENSE_CODECS,
    PRQ_DENSE_CODECS,
    dense_block_codec,
    prq_group_size,
)

from b12x._lib.quant.block_codec import BLOCK_CODECS, IQ2_CODECS, block_codec

import math
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import torch
import triton

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.dense_gemm._prefill_128x256 import prefill_128x256_pdl_enabled
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import current_cuda_stream, cuda_stream_to_int
from b12x._lib.utils.dsmem import get_active_sm_count, sm120_dsmem_context_key
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan
from b12x.preparation.types import _CompositePlan
from ._tuning import (
    MXFP8_PREFILL_MIN_ROWS as _MXFP8_PREFILL_MIN_ROWS,
    MXFP8_A16_DEQUANT_MIN_ROWS,
    BlockscaledConfig,
    BlockscaledQuery,
    TUNING,
    effective_a16_config,
    functional_mxfp8_quantization,
    mxfp8_a16_dequant,
    prefill_variant_flags,
    mxfp8_sm89_a16_dequant,
    quantized_expected_m,
    quantized_query,
)

def _rmsnorm_weight_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float32:
        return "float32"
    raise ValueError(
        f"rmsnorm_weight must have dtype torch.bfloat16 or torch.float32, got {dtype}"
    )


def _normalize_rmsnorm_dtype_name(value) -> str:
    if isinstance(value, torch.dtype):
        return _rmsnorm_weight_dtype_name(value)
    if isinstance(value, str) and value in ("bfloat16", "float32"):
        return value
    raise ValueError(
        "rmsnorm_weight_dtype must be 'bfloat16' or 'float32'"
    )


def _validate_rmsnorm_weight_tensor(
    weight,
    *,
    in_features: int,
    device: torch.device,
    dtype_name: str | None = None,
) -> str:
    if not isinstance(weight, torch.Tensor):
        raise ValueError("rmsnorm_weight must be a torch.Tensor")
    if weight.device != device:
        raise ValueError(
            f"rmsnorm_weight must reside on {device}, got {weight.device}"
        )
    actual = _rmsnorm_weight_dtype_name(weight.dtype)
    if dtype_name is not None and actual != dtype_name:
        raise ValueError(
            f"rmsnorm_weight dtype {actual} differs from prepared dtype {dtype_name}"
        )
    if weight.ndim != 1 or int(weight.shape[0]) != int(in_features):
        raise ValueError(
            f"rmsnorm_weight must have shape ({int(in_features)},), "
            f"got {tuple(weight.shape)}"
        )
    if not weight.is_contiguous():
        raise ValueError("rmsnorm_weight must be contiguous")
    if not (hasattr(weight, "fake_mode") or weight.device.type == "meta"):
        if int(weight.numel()) > 0 and int(weight.data_ptr()) % 16 != 0:
            raise ValueError("rmsnorm_weight requires 16-byte alignment")
        if (
            int(weight.storage_offset()) * int(weight.element_size())
            + int(weight.numel()) * int(weight.element_size())
            > int(weight.untyped_storage().nbytes())
        ):
            raise ValueError("rmsnorm_weight exceeds its backing storage")
    return actual


def _validate_rmsnorm_eps(rmsnorm_eps) -> float:
    if isinstance(rmsnorm_eps, bool):
        raise ValueError("rmsnorm_eps must be a finite nonnegative number")
    try:
        value = float(rmsnorm_eps)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "rmsnorm_eps must be a finite nonnegative number"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("rmsnorm_eps must be a finite nonnegative number")
    return value


def _resolve_plan_query(plan, rows: int | None = None):
    """Resolve a scalar plan query or the matching variant of a composite plan."""
    if plan is None:
        return None
    if hasattr(plan, "query"):
        return plan.query
    variants = getattr(plan, "variants", None)
    if variants:
        child_queries = [child.query for child in variants.values()]
        for field in (
            "recipe",
            "output_dtype",
            "source_activation",
            "rmsnorm_weight_dtype",
        ):
            reference = getattr(child_queries[0], field, None)
            for child_query in child_queries[1:]:
                if getattr(child_query, field, None) != reference:
                    raise ValueError(
                        f"composite plan variants disagree on {field}"
                    )
        if rows is not None:
            rows = int(rows)
            if rows in variants:
                return variants[rows].query
            metadata = getattr(plan, "capacity_metadata", None) or {}
            cutoff = metadata.get("a16_max_tokens")
            if cutoff and rows <= int(cutoff) and int(cutoff) in variants:
                return variants[int(cutoff)].query
        return variants[max(variants)].query
    return getattr(plan, "query", None)


def resolve_blockscaled_output_dtype(
    *,
    is_mxfp8_bf16: bool,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    plan: Plan | None = None,
    default_dtype: torch.dtype = torch.bfloat16,
    rows: int | None = None,
) -> torch.dtype:
    """Resolve and validate one blockscaled output dtype across all declarations."""
    allowed = (
        (torch.bfloat16, torch.float32)
        if bool(is_mxfp8_bf16)
        else (torch.bfloat16,)
    )
    if out_dtype is not None and out_dtype not in allowed:
        raise ValueError(
            f"blockscaled output dtype must be in {allowed}, got {out_dtype}"
        )
    if out is not None and out.dtype not in allowed:
        raise ValueError(
            "blockscaled caller-owned output dtype must be in "
            f"{allowed}, got {out.dtype}"
        )
    planned_dtype = None
    if plan is not None:
        resolved_query = _resolve_plan_query(plan, rows=rows)
        if resolved_query is None:
            raise ValueError("prepared plan has no query")
        raw = getattr(resolved_query, "output_dtype", "bfloat16")
        if isinstance(raw, torch.dtype):
            planned_dtype = raw
        elif isinstance(raw, str):
            planned_dtype = getattr(torch, raw.removeprefix("torch."), None)
        if planned_dtype not in allowed:
            raise ValueError(
                f"prepared plan output_dtype={raw!r} must be in {allowed}"
            )
    if out_dtype is not None and out is not None and out.dtype != out_dtype:
        raise ValueError("out_dtype disagrees with caller-owned output")
    if (
        planned_dtype is not None
        and out_dtype is not None
        and out_dtype != planned_dtype
    ):
        raise ValueError(
            f"blockscaled output dtype {out_dtype} differs from prepared plan "
            f"output_dtype={str(planned_dtype).removeprefix('torch.')!r}"
        )
    if planned_dtype is not None and out is not None and out.dtype != planned_dtype:
        raise ValueError(
            f"blockscaled output dtype {out.dtype} differs from prepared plan "
            f"output_dtype={str(planned_dtype).removeprefix('torch.')!r}"
        )
    if out_dtype is not None:
        return out_dtype
    if out is not None:
        return out.dtype
    if planned_dtype is not None:
        return planned_dtype
    return default_dtype


def _compile_query_payload(query):
    return {
        name: value
        for name, value in TUNING.encode_query(query).items()
        if name != "autotune_effort"
    }


def _decode_query(payload):
    values = dict(payload)
    values["autotune_effort"] = "default"
    values["codegen"] = FrozenMapping(values["codegen"])
    return BlockscaledQuery(**values)


def _lower_dense_with_hint(query, config, device, expected_m):
    from b12x.gemm._preparation import _configured_lowering
    from b12x.gemm._tuning import TUNING as DENSE_TUNING, _is_sm121_device

    inner = quantized_query(query, expected_m=expected_m)
    dense_config = (
        DENSE_TUNING.decode_config(config.dense_config)
        if config.dense_config is not None
        else DENSE_TUNING.default_config(inner, device.identity)
    )
    lowering = _configured_lowering(inner, dense_config, device.identity)
    if config.prefill_variant is not None and lowering.mma_tiler_mn == (128, 256):
        atom_241, use_sk = prefill_variant_flags(config.prefill_variant)
        lowering = replace(
            lowering,
            prefill_atom_241=atom_241,
            prefill_streamk=use_sk,
        )
    elif (
        config.mode == "quantized"
        and config.dense_config is None
        and config.prefill_variant is None
        and query.recipe == "mxfp8"
        and _is_sm121_device(device.identity)
        and lowering.mma_tiler_mn == (128, 256)
        and lowering.tile_k == 64
        and not lowering.swap_ab
        and lowering.policy.split_k_slices == 1
    ):
        lowering = replace(
            lowering,
            prefill_atom_241=True,
            prefill_streamk=False,
        )
    if query.recipe == "nrv2":
        lowering = replace(
            lowering,
            b_storage_k=query.padded_in_features // 4,
            weight_codec="nrv2",
            sfb_k_reuse=False,
            direct_sfa_live16=False,
            direct_m1_wo_a_inputs=False,
        )
    return lowering


def _has_mxfp8_prefill_regime(query):
    return (
        query.recipe == "mxfp8"
        and query.expected_m is None
        and query.num_tokens >= _MXFP8_PREFILL_MIN_ROWS
    )


def _dense_lowering(query, config, device):
    # Both programs are compiled for the declared capacity. The large-row hint
    # must not force underfilled short prefills onto a large M tile.
    expected_m = quantized_expected_m(query)
    return _lower_dense_with_hint(query, config, device, expected_m)


def _short_dense_lowering(query, config, device):
    if not _has_mxfp8_prefill_regime(query):
        return None
    return _lower_dense_with_hint(
        query, replace(config, dense_config=None, prefill_variant=None), device, None
    )


def _pad_activation_scale_rows(query, lowering):
    # Compact staging reads scale rows 0-15; inactive output rows are discarded.
    return not (
        query.recipe == "nvfp4"
        and lowering is not None
        and lowering.m <= 16
        and lowering.mma_tiler_mn in ((16, 32), (16, 64))
        and lowering.tile_k == 1024
        and lowering.load_path == "tma"
        and not lowering.swap_ab
        and not lowering.fused_quant
        and not lowering.direct_m1_wo_a_inputs
        and not lowering.programmatic_serialization
        and not lowering.quantize_c
    )


def _packed_pdl_key(
    query_payload,
    config_payload,
    dense_payload,
    short_dense_payload,
    ordinal,
    sm_count,
    capability,
):
    del (
        query_payload,
        dense_payload,
        short_dense_payload,
        sm_count,
        capability,
    )
    dsmem_key = sm120_dsmem_context_key(ordinal, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
    if (
        isinstance(config_payload, Mapping)
        and config_payload.get("tc_gemv_dsmem") is True
        and not dsmem_key[0]
    ):
        dsmem_key = (True, get_active_sm_count(ordinal))
    from ..bf16_gemv._tensor_core import (
        sm89_w11a_gemv_enabled,
        sm89_w12d_gemv_enabled,
    )
    from b12x._lib.sm80_pipeline import target_is_pre_hopper
    from b12x._lib.sm89_fp8 import (
        sm89_dense_mma_mode,
        sm89_dense_w11c_enabled,
        sm89_dense_w13d_enabled,
        sm89_dense_w13d_splitk_mode,
    )

    is_sm89 = target_is_pre_hopper()
    return (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MXFP8_TC_GEMV_PDL"),
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL"),
        prefill_128x256_pdl_enabled(ordinal),
        dsmem_key,
        is_sm89,
        sm89_w11a_gemv_enabled() if is_sm89 else False,
        sm89_w12d_gemv_enabled() if is_sm89 else False,
        sm89_dense_mma_mode() if is_sm89 else "",
        sm89_dense_w11c_enabled() if is_sm89 else False,
        sm89_dense_w13d_enabled() if is_sm89 else False,
        sm89_dense_w13d_splitk_mode() if is_sm89 else "0",
    )


@program_cache(scope="preparation", context_key=_packed_pdl_key)
def compile_packed(
    query_payload,
    config_payload,
    dense_payload,
    short_dense_payload,
    ordinal,
    sm_count,
    capability,
):
    import cutlass
    from . import _quantize_cute, _reduce

    query = _decode_query(query_payload)
    config = BlockscaledConfig.from_config(FrozenMapping(config_payload))
    fp4 = query.recipe in ("nvfp4", "mxfp4", "nrv2")
    nvfp4_weight = query.recipe == "nvfp4"
    has_weight_global_scale = query.global_scale_kind != "none"
    group = 16 if query.recipe in ("nvfp4", "nrv2") else 32
    with torch.cuda.device(ordinal):
        activation_program = {}
        if query.source_activation == "swiglu_bf16" and not config.fuse_swiglu:
            from b12x.norm.hyperconnection import _cute as activation

            activation_program["swiglu"] = activation._compile(
                (
                    "blockscaled_swiglu_bf16",
                    query.in_features,
                    query.swiglu_limit,
                    query.round_silu,
                ),
                activation._Pointwise(
                    "swiglu",
                    cutlass.BFloat16,
                    query.in_features,
                    float("inf") if query.swiglu_limit is None else query.swiglu_limit,
                    query.round_silu,
                ),
                3,
                torch.device("cuda", ordinal),
                runtime_int64s=1,
            )
        if config.mode == "a16":
            if config.a16_backend == "tc_gemv":
                if query.recipe in ("nvfp4", "mxfp4"):
                    from ._nvfp4_tc_gemv import compile_nvfp4_tc_gemv

                    if query.rmsnorm_weight_dtype is not None:
                        gemm = compile_nvfp4_tc_gemv(
                            ordinal,
                            query.out_features,
                            query.in_features,
                            query.padded_in_features,
                            query.num_tokens,
                            config.split_k,
                            config.mma_warps or 4,
                            config.tile_n or 16,
                            alpha_reciprocal=query.global_scale_kind == "reciprocal",
                            recipe=query.recipe,
                            rmsnorm_weight_dtype=query.rmsnorm_weight_dtype,
                        )
                    else:
                        gemm = compile_nvfp4_tc_gemv(
                            ordinal,
                            query.out_features,
                            query.in_features,
                            query.padded_in_features,
                            query.num_tokens,
                            config.split_k,
                            config.mma_warps or 4,
                            config.tile_n or 16,
                            alpha_reciprocal=query.global_scale_kind == "reciprocal",
                            recipe=query.recipe,
                        )
                elif query.recipe == "q8_0":
                    from ._q8_0_tc_gemv import compile_q8_0_tc_gemv

                    gemm = compile_q8_0_tc_gemv(
                        ordinal,
                        query.out_features,
                        query.in_features,
                        query.num_tokens,
                        config.split_k,
                        config.mma_warps or 8,
                    )
                elif query.recipe in NRV2_DENSE_CODECS:
                    from ._nrv2_tc_gemv import compile_nrv2_tc_gemv

                    gemm = compile_nrv2_tc_gemv(
                        ordinal,
                        query.out_features,
                        query.padded_in_features,
                        query.num_tokens,
                        config.tile_n,
                        config.split_k,
                        config.mma_warps or 8,
                        query.source_contiguous,
                        group_size=prq_group_size(query.recipe),
                        has_global_scale=has_weight_global_scale,
                    )
                elif query.recipe in NRV3_DENSE_CODECS:
                    from ._nrv3_tc_gemv import compile_nrv3_tc_gemv

                    gemm = compile_nrv3_tc_gemv(
                        ordinal,
                        query.out_features,
                        query.padded_in_features,
                        query.num_tokens,
                        config.tile_n,
                        config.split_k,
                        config.mma_warps or 8,
                        query.source_contiguous,
                        group_size=prq_group_size(query.recipe),
                        has_global_scale=has_weight_global_scale,
                    )
                else:
                    from ._mxfp8_tc_gemv import compile_mxfp8_tc_gemv

                    gemm = compile_mxfp8_tc_gemv(
                        ordinal,
                        query.out_features,
                        query.in_features,
                        query.padded_in_features,
                        query.num_tokens,
                        config.split_k,
                        config.mma_warps or 8,
                        config.tile_n or 16,
                        use_dsmem=config.tc_gemv_dsmem,
                        output_dtype=query.output_dtype,
                    )
                return {
                    "gemm": gemm,
                    **activation_program,
                }
            if config.a16_backend == "simt_gemv":
                if config.split_k is not None and config.split_k < 0:
                    from ._mxfp8_simt_gemv import compile_mxfp8_simt_streamk_gemv

                    num_ctas = abs(int(config.split_k)) * int(sm_count)
                    return {
                        "gemm": compile_mxfp8_simt_streamk_gemv(
                            ordinal,
                            query.out_features,
                            query.in_features,
                            query.padded_in_features,
                            rows_per_tile=config.tile_m,
                            cols_per_tile=config.tile_n,
                            block_threads=(config.mma_warps or 4) * 32,
                            num_ctas=num_ctas,
                        ),
                        **activation_program,
                    }
                from ._mxfp8_simt_gemv import compile_mxfp8_simt_gemv

                return {
                    "gemm": compile_mxfp8_simt_gemv(
                        ordinal,
                        query.out_features,
                        query.in_features,
                        query.padded_in_features,
                        rows_per_tile=config.tile_m,
                        cols_per_cta=config.tile_n,
                        block_threads=(config.mma_warps or 2) * 32,
                    ),
                    **activation_program,
                }
            if config.tile_n == 4:
                from ._iq2_xs_gemv import compile_gemv

                return {
                    "gemm": compile_gemv(
                        ordinal,
                        query.out_features,
                        query.in_features,
                        config.tile_m,
                        query.recipe,
                        has_global_scale=has_weight_global_scale,
                    )
                }
            if (
                tuple(capability) == (8, 9)
                and query.recipe == "mxfp8"
                and config.a16_backend == "auto"
            ):
                from ._dequant import (
                    DEQUANT_BLOCK_K,
                    DEQUANT_BLOCK_R,
                    _dequantize_mxfp8,
                )

                k = query.in_features
                return {
                    **activation_program,
                    "dequant": _dequantize_mxfp8.warmup(
                        torch.float8_e4m3fn,
                        torch.uint8,
                        torch.bfloat16,
                        query.out_features,
                        0,
                        K=k,
                        BLOCK_R=DEQUANT_BLOCK_R,
                        BLOCK_K=DEQUANT_BLOCK_K,
                        W_K=query.padded_in_features,
                        grid=(
                            triton.cdiv(query.out_features, DEQUANT_BLOCK_R),
                            triton.cdiv(k, DEQUANT_BLOCK_K),
                            1,
                        ),
                        num_warps=4,
                        num_stages=1,
                        enable_fp_fusion=False,
                    ),
                }
            bn, bk, slices = effective_a16_config(query, config)
            gemm = _module__lib_dense_gemm_compile._get_compiled_dense_gemm(
                query.out_features,
                query.padded_in_features,
                1,
                slices,
                "k",
                "k",
                "n",
                cutlass.BFloat16,
                cutlass.Uint8,
                cutlass.Float32 if slices > 1 else cutlass.BFloat16,
                cutlass.Float32,
                16 if nvfp4_weight else 32,
                16,
                bk,
                (config.tile_m or 16, bn),
                (1, 1),
                _module__lib_dense_gemm_config._DenseGemmPolicy(
                    True, True, False, slices, False, False
                ),
                sm_count,
                f"sm_{capability[0]}{capability[1]}{'a' if capability[0] >= 9 else ''}",
                "tma",
                query.recipe in DENSE_BLOCK_CODECS and config.tile_m == 8,
                False,
                False,
                alpha_is_one=not has_weight_global_scale,
                target_occupancy_override=1,
                weight_only=query.recipe,
                mma_warps=config.mma_warps,
                alpha_reciprocal=query.global_scale_kind == "reciprocal",
                input_k=query.in_features,
                device_ordinal=ordinal,
            )
            programs = {"gemm": gemm, **activation_program}
            if slices > 1:
                programs["reduce"] = _reduce.compile_reduce(
                    query.out_features, slices, ordinal
                )
            if mxfp8_a16_dequant(query, config):
                from ._dequant import (
                    DEQUANT_BLOCK_K,
                    DEQUANT_BLOCK_R,
                    _dequantize_mxfp8,
                )

                k = query.in_features
                programs["dequant"] = _dequantize_mxfp8.warmup(
                    torch.float8_e4m3fn,
                    torch.uint8,
                    torch.bfloat16,
                    query.out_features,
                    0,
                    K=k,
                    BLOCK_R=DEQUANT_BLOCK_R,
                    BLOCK_K=DEQUANT_BLOCK_K,
                    W_K=query.padded_in_features,
                    grid=(
                        triton.cdiv(query.out_features, DEQUANT_BLOCK_R),
                        triton.cdiv(k, DEQUANT_BLOCK_K),
                        1,
                    ),
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            return programs
        programs = dict(
            _module__lib_dense_gemm_preparation._compile_dense_lowering(
                dense_payload, ordinal
            )
        )
        if short_dense_payload is not None:
            programs.update(
                {
                    "short_" + name: program
                    for name, program in _module__lib_dense_gemm_preparation._compile_dense_lowering(
                        short_dense_payload, ordinal
                    ).items()
                }
            )
        programs.update(activation_program)
        if functional_mxfp8_quantization(query, config):
            from b12x._lib.quant import mxfp8_rows

            rows = query.num_tokens if query.expected_m is None else query.expected_m
            subgroup = 8 if rows <= 8 else mxfp8_rows._WARP_SUBGROUP_WIDTH
            threads = 128 if rows <= 8 else mxfp8_rows._THREADS
            programs["quantize"] = mxfp8_rows._get_compiled_mxfp8_rows_quant(
                query.padded_in_features,
                torch.bfloat16,
                subgroup,
                threads,
                "linear",
                device_ordinal=ordinal,
                sm_count=sm_count,
            )
        else:
            dense_lowering = (
                _module__lib_dense_gemm_preparation._DenseLowering.from_dict(
                    dense_payload
                )
            )
            short_lowering = (
                None
                if short_dense_payload is None
                else _module__lib_dense_gemm_preparation._DenseLowering.from_dict(
                    short_dense_payload
                )
            )
            release_dependents = bool(dense_lowering.programmatic_serialization) or (
                short_lowering is not None
                and bool(short_lowering.programmatic_serialization)
            )
            # Pad scale rows if any compiled lowering requires it. For mxfp8
            # (including dense RoPE epilogue callers), _pad_activation_scale_rows
            # is unconditionally True.
            pad_scale_rows = _pad_activation_scale_rows(query, dense_lowering) or (
                short_lowering is not None
                and _pad_activation_scale_rows(query, short_lowering)
            )
            programs["quantize"] = _quantize_cute.compile_blockscaled_quantize(
                query.in_features,
                query.padded_in_features,
                fp4,
                query.global_scale_kind == "reciprocal",
                group,
                config.fuse_swiglu,
                pad_scale_rows,
                query.source_aligned,
                release_dependents,
                ordinal,
                swiglu_limit=query.swiglu_limit,
                round_silu=query.round_silu,
            )
        return programs


def _mxfp8_bases_nbytes(query):
    from b12x.gemm._shared.wo_mxfp8 import (
        MXFP8_SCALE_K_TILE,
        MXFP8_SCALE_ROW_TILE,
        MXFP8_SCALE_VEC_SIZE,
    )

    rows, k = query.num_tokens, query.padded_in_features
    scale_columns = k // MXFP8_SCALE_VEC_SIZE
    tiles = -(-rows // MXFP8_SCALE_ROW_TILE) * -(-scale_columns // MXFP8_SCALE_K_TILE)
    return rows * k + rows * scale_columns + tiles * 32 * 4 * 4


def _owned_bytes(query, config, device=None):
    if query.workspace_form != "owned":
        return 0
    owned = _workspace_bytes(query, config, device)
    if functional_mxfp8_quantization(query, config):
        owned += _mxfp8_bases_nbytes(query)
    return owned


def _activation_bytes(query, config):
    if query.source_activation == "swiglu_bf16" and not config.fuse_swiglu:
        return triton.cdiv(query.num_tokens * query.in_features * 2, 256) * 256
    return 0


def _workspace_bytes(query, config, device=None):
    return _activation_bytes(query, config) + _projection_workspace_bytes(
        query, config, device
    )


def _streamk_workspace_bytes(query, config, device) -> int:
    """Transient Stream-K scratch for Prefill128x256 (0 B for owned/non-128x256)."""
    if (
        query.workspace_form != "provided"
        or config.mode == "a16"
        or query.recipe != "mxfp8"
        or config.dense_config is None
    ):
        return 0
    if (
        config.dense_config.get("tile_m") != 128
        or config.dense_config.get("tile_n") != 256
        or (config.dense_config.get("split_k_slices") or 1) != 1
        or config.dense_config.get("swap_ab")
    ):
        return 0
    if config.prefill_variant in ("v15_421_dp", "v15_241_dp"):
        return 0
    from b12x._lib.dense_gemm._prefill_128x256 import (
        streamk_required_bytes,
        streamk_should_auto_enable,
    )
    from b12x._lib.dense_gemm.config import (
        _prefill_128x256_streamk_enabled,
        _prefill_128x256_v15_enabled,
    )

    if not (_prefill_128x256_v15_enabled() and _prefill_128x256_streamk_enabled()):
        return 0
    sm_count = (
        int(device.sm_count)
        if device is not None and getattr(device, "sm_count", None)
        else 188
    )
    if config.prefill_variant is None and not streamk_should_auto_enable(
        query.num_tokens,
        query.out_features,
        1,
        query.padded_in_features,
        sm_count,
    ):
        return 0
    return streamk_required_bytes(
        query.num_tokens,
        query.out_features,
        1,
        query.padded_in_features,
        sm_count,
    )


def _projection_workspace_bytes(query, config, device):
    if config.mode == "a16":
        if config.a16_backend == "tc_gemv":
            if query.recipe in ("nvfp4", "mxfp4"):
                from ._nvfp4_tc_gemv import nvfp4_tc_gemv_workspace_bytes

                return nvfp4_tc_gemv_workspace_bytes(
                    query.num_tokens,
                    query.out_features,
                    config.split_k,
                    config.tile_n or 16,
                )
            if query.recipe == "q8_0":
                from ._q8_0_tc_gemv import q8_0_tc_gemv_workspace_bytes

                return q8_0_tc_gemv_workspace_bytes(
                    query.num_tokens, query.out_features, config.split_k
                )
            if query.recipe in NRV2_DENSE_CODECS:
                from ._nrv2_tc_gemv import nrv2_tc_gemv_workspace_bytes

                return nrv2_tc_gemv_workspace_bytes(
                    query.num_tokens,
                    query.out_features,
                    config.tile_n,
                    config.split_k,
                )
            if query.recipe in NRV3_DENSE_CODECS:
                from ._nrv3_tc_gemv import nrv3_tc_gemv_workspace_bytes

                return nrv3_tc_gemv_workspace_bytes(
                    query.num_tokens,
                    query.out_features,
                    config.tile_n,
                    config.split_k,
                )
            from ._mxfp8_tc_gemv import (
                mxfp8_tc_gemv_active_k,
                mxfp8_tc_gemv_workspace_bytes,
            )

            active_k = mxfp8_tc_gemv_active_k(
                query.in_features, query.padded_in_features
            )
            sms = 114 if device is None else device.sm_count
            return mxfp8_tc_gemv_workspace_bytes(
                query.num_tokens,
                query.out_features,
                config.split_k,
                config.tile_n or 16,
                active_k=active_k,
                sm_count=sms,
            )
        if config.a16_backend == "simt_gemv":
            if config.split_k is not None and config.split_k < 0:
                from ._mxfp8_simt_gemv import mxfp8_simt_streamk_workspace_bytes

                sms = 114 if device is None else device.sm_count
                return mxfp8_simt_streamk_workspace_bytes(
                    config.tile_m,
                    query.out_features,
                    query.in_features,
                    abs(config.split_k) * sms,
                    cols_per_tile=config.tile_n,
                )
            return 0
        slices = effective_a16_config(query, config)[2]
        partials = (
            slices * query.num_tokens * query.out_features * 4 if slices > 1 else 0
        )
        if mxfp8_a16_dequant(query, config) or mxfp8_sm89_a16_dequant(
            query, config, device
        ):
            return max(partials, query.out_features * query.in_features * 2)
        return partials
    pre_hopper = device is not None and device.compute_capability[0] < 9
    if functional_mxfp8_quantization(query, config):
        base_bytes = 0
        if (
            pre_hopper
            or not query.codegen["split_k_atomic"]
            or not query.allow_bf16_atomic_reduction
        ):
            slices = _quantized_workspace_slices(query, config, device)
            if slices > 1:
                base_bytes = slices * query.num_tokens * query.out_features * 4
        return max(base_bytes, _streamk_workspace_bytes(query, config, device))
    return _quantized_layout(query, config, device)[-1]


def _quantized_workspace_slices(query, config, device):
    if config.dense_config is not None:
        return config.dense_config["split_k_slices"] or 1
    pre_hopper = device is not None and device.compute_capability[0] < 9
    if (
        not pre_hopper
        and query.codegen["split_k_atomic"]
        and query.allow_bf16_atomic_reduction
    ):
        return 1
    from b12x.gemm._preparation import _default_lowering

    inner = quantized_query(query, expected_m=quantized_expected_m(query))
    return _default_lowering(inner, device).policy.split_k_slices


def _quantized_layout(query, config, device):
    from ._a16 import _layout

    scale_start, alpha_start, partial_start, needed = _layout(
        query.num_tokens,
        query.out_features,
        query.padded_in_features,
        query.recipe in ("nvfp4", "mxfp4", "nrv2"),
        group=16 if query.recipe in ("nvfp4", "nrv2") else 32,
        split_k=_quantized_workspace_slices(query, config, device),
    )
    sk_bytes = _streamk_workspace_bytes(query, config, device)
    if sk_bytes > 0:
        needed = max(needed, partial_start + sk_bytes)
    return scale_start, alpha_start, partial_start, needed


@dataclass(frozen=True)
class _PackedExecutionState:
    query: BlockscaledQuery
    config: BlockscaledConfig
    device: torch.device
    programs: dict
    dense: object | None
    alpha_one: torch.Tensor | None
    offsets: tuple | None
    required_workspace: int
    workspace: torch.Tensor | None = None
    mxfp8_bases: tuple | None = None
    short_dense: object | None = None
    iq2_lut: torch.Tensor | None = None
    tc_flags: torch.Tensor | tuple[torch.Tensor, ...] | None = None
    device_capability: tuple[int, int] | None = None
    _owner: _module__lib_dense_gemm_buffers._OwnedWorkspace = field(
        default_factory=_module__lib_dense_gemm_buffers._OwnedWorkspace,
        compare=False,
        repr=False,
    )

    @property
    def owned_nbytes(self) -> int:
        owned = 0 if self.workspace is None else self.workspace.numel()
        if self.mxfp8_bases is not None:
            owned += sum(
                base.numel() * base.element_size() for base in self.mxfp8_bases
            )
        return owned

    def _mxfp8_rows(self, m, bases):
        from b12x.gemm._shared.wo_mxfp8 import (
            MXFP8_SCALE_ROW_TILE,
            mxfp8_rows_from_bases,
        )

        values_base, scale_rows_base, scale_physical_base = bases
        tiles = -(-m // MXFP8_SCALE_ROW_TILE)
        return mxfp8_rows_from_bases(
            values_base[:m],
            scale_rows_base[:, :m],
            scale_physical_base[:, :tiles],
            m,
            self.query.padded_in_features,
            num_groups=1,
        )

    def run(
        self,
        source,
        values,
        scales,
        global_scale,
        *,
        activation_scale=None,
        out=None,
        workspace=None,
        stream=None,
        rmsnorm_weight=None,
        rmsnorm_eps=1e-6,
    ):
        from ._a16 import (
            _check_tensor,
            _overlap,
            _stream_context,
            _validate_output,
            scale_storage,
        )
        from ._linear import _source_2d, _pad_k

        q, config = self.query, self.config
        nvfp4_weight = q.recipe == "nvfp4"
        has_weight_global_scale = q.global_scale_kind != "none"
        nvfp4_act = q.recipe in ("nvfp4", "nrv2")
        fp4 = q.recipe in ("nvfp4", "mxfp4", "nrv2")
        group = 16 if nvfp4_act else 32
        iq2 = q.recipe in DENSE_BLOCK_CODECS
        if source.device != self.device or source.dtype != torch.bfloat16:
            raise ValueError("packed source differs from prepared dtype/device")
        source_width = q.in_features * (
            2 if q.source_activation == "swiglu_bf16" else 1
        )
        if source.ndim < 2 or source.shape[-1] != source_width:
            raise ValueError("packed source logical K differs from preparation")
        m = source.numel() // source_width
        if m and (m > q.num_tokens or (q.expected_m is not None and m != q.num_tokens)):
            raise ValueError(
                "packed execution exceeds its capacity or differs from its exact M"
            )
        is_tc_gemv = config.mode == "a16" and config.a16_backend in ("tc_gemv", "simt_gemv")
        source_layout_ok = source.is_contiguous() or (
            is_tc_gemv
            and source.ndim == 2
            and source.stride(1) == 1
            and source.stride(0) % 8 == 0
        )
        source_align_ok = bool(source.data_ptr() % 16 == 0) and source_layout_ok
        if is_tc_gemv:
            if not source_layout_ok or (source_align_ok != q.source_aligned and m):
                raise ValueError(
                    "packed TC-GEMV source layout differs from preparation"
                )
        elif source.is_contiguous() != q.source_contiguous or (
            bool(source.data_ptr() % 16 == 0) != q.source_aligned and m
        ):
            raise ValueError("packed source layout differs from preparation")
        if (out is None) != (q.output_mode == "functional"):
            raise ValueError("packed output form differs from preparation")
        if rmsnorm_weight is not None and q.rmsnorm_weight_dtype is None:
            raise ValueError(
                "rmsnorm_weight supplied for a plan not prepared with fused RMSNorm"
            )
        if q.rmsnorm_weight_dtype is not None and rmsnorm_weight is None:
            raise ValueError(
                "prepared fused RMSNorm plan requires rmsnorm_weight"
            )
        if q.workspace_form == "provided":
            if workspace is None and self.required_workspace:
                raise ValueError(
                    "packed execution requires its caller-provided workspace"
                )
        elif workspace is not None:
            raise ValueError(
                "owned-workspace execution does not accept a caller workspace"
            )
        else:
            workspace = self.workspace
        if (activation_scale is not None) != q.activation_scale_available:
            raise ValueError("activation-scale presence differs from preparation")
        stored_k = (
            dense_block_codec(q.recipe).storage_bytes(q.padded_in_features)
            if iq2
            else q.padded_in_features // (2 if fp4 else 1)
        )
        _check_tensor(
            "weight",
            values,
            self.device,
            torch.uint8 if fp4 or iq2 else torch.float8_e4m3fn,
        )
        if values.shape != (q.out_features, stored_k):
            raise ValueError("packed weight geometry differs from preparation")
        if iq2:
            spec = dense_block_codec(q.recipe)
            if tuple(scales.shape) != (
                ((q.out_features + 127) // 128, q.in_features // 256, 1280)
                if q.recipe == "iq2_xs"
                else (
                    q.in_features // spec.block_weights,
                    q.out_features,
                    spec.metadata_bytes,
                )
            ):
                raise ValueError(
                    f"{q.recipe.upper()} metadata geometry differs from preparation"
                )
            scale_bytes = scales
        else:
            if q.recipe == "mxfp4":
                from ._nvfp4_tc_gemv import _validate_mxfp4_swizzled_scale_layout

                _validate_mxfp4_swizzled_scale_layout(
                    scales,
                    groups=1,
                    rank=q.out_features,
                    k=q.padded_in_features,
                    name="weight scale",
                )
                # The legacy physical-scale flattener treats any 6-D input as the
                # canonical MMA view; normalize physical tiled storage first.
                if scales.ndim == 6 and scales.is_contiguous():
                    scales = scales.reshape(-1)
            if q.recipe == "mxfp8":
                scales = _mxfp8_weight_view(
                    scales, q.out_features, q.padded_in_features, self.device
                )
            scale_bytes = scale_storage(
                scales, q.out_features, q.padded_in_features, group
            )
        _check_tensor("weight scale", scale_bytes, self.device, torch.uint8)
        if has_weight_global_scale:
            _check_tensor(
                "weight global scale", global_scale, self.device, torch.float32
            )
            if global_scale.numel() != 1:
                raise ValueError("weight global scale must be scalar")
        elif global_scale is not None:
            raise ValueError("this weight recipe has no global scale")
        eps_value = None
        if q.rmsnorm_weight_dtype is not None:
            from ._nvfp4_tc_gemv import _normalize_and_validate_stream

            _normalize_and_validate_stream(
                stream,
                expected_device=self.device,
                ordinal=0 if self.device.index is None else int(self.device.index),
            )
            _validate_rmsnorm_weight_tensor(
                rmsnorm_weight,
                in_features=q.in_features,
                device=self.device,
                dtype_name=q.rmsnorm_weight_dtype,
            )
            eps_value = _validate_rmsnorm_eps(rmsnorm_eps)
            if out is not None and _overlap(rmsnorm_weight, out):
                raise ValueError("rmsnorm_weight must not overlap output")
            if workspace is not None and _overlap(rmsnorm_weight, workspace):
                raise ValueError("rmsnorm_weight must not overlap workspace")
        if m == 0:
            return _validate_output(
                source, out, q.out_features, dtype=getattr(torch, q.output_dtype)
            )
        core = (
            self.short_dense
            if self.short_dense is not None and m < _MXFP8_PREFILL_MIN_ROWS
            else self.dense
        )
        with (
            torch.cuda.device(self.device),
            _stream_context(stream, self.device),
            (
                self._owner.use(workspace, self.mxfp8_bases)
                if q.workspace_form == "owned"
                else nullcontext((workspace, None))
            ) as (workspace, bases),
        ):
            if functional_mxfp8_quantization(q, config):
                contiguous = _pad_k(_source_2d(source), q.padded_in_features)
                _check_tensor(
                    "quantizer source", contiguous, self.device, torch.bfloat16
                )
                packed = self._mxfp8_rows(m, bases)
                self.programs["quantize"](
                    contiguous, packed.values, packed.scale_rows, packed.scale_mma
                )
                result = core.run(
                    (packed.values.view(m, stored_k, 1), packed.scale_mma),
                    (
                        values.view(q.out_features, stored_k, 1),
                        scales.view(torch.float8_e8m0fnu),
                    ),
                    stream=stream,
                    split_k_workspace=None
                    if workspace is None
                    else workspace.view(torch.float32),
                )[:, :, 0]
                return result.view(*source.shape[:-1], q.out_features)
            if not is_tc_gemv:
                _check_tensor("source", source, self.device, torch.bfloat16)
            elif source.numel() and source.data_ptr() % 16:
                raise ValueError("source must be 16-byte aligned")
            out = _validate_output(
                source, out, q.out_features, dtype=getattr(torch, q.output_dtype)
            )
            reads = (source, values, scale_bytes) + (
                (global_scale,) if has_weight_global_scale else ()
            ) + (
                (rmsnorm_weight,) if rmsnorm_weight is not None else ()
            )
            if q.recipe in IQ2_CODECS:
                reads += (self.iq2_lut,)
            if any(_overlap(out, tensor) for tensor in reads):
                raise ValueError("output must not overlap packed inputs")
            if workspace is not None:
                _check_tensor("workspace", workspace, self.device, torch.uint8)
                if workspace.numel() < self.required_workspace:
                    raise ValueError(
                        "workspace is smaller than the prepared requirement"
                    )
                if any(_overlap(workspace, tensor) for tensor in (*reads, out)):
                    raise ValueError(
                        "workspace must not overlap packed operands/output"
                    )
            if nvfp4_act and config.mode == "quantized":
                _check_tensor(
                    "activation scale", activation_scale, self.device, torch.float32
                )
                if activation_scale.numel() != 1:
                    raise ValueError("activation global scale must be scalar")
                if _overlap(out, activation_scale) or _overlap(
                    workspace, activation_scale
                ):
                    raise ValueError(
                        "activation scale must not overlap output/workspace"
                    )
            activation_bytes = _activation_bytes(q, config)
            if activation_bytes:
                from b12x.norm.hyperconnection._cute import _pointer

                activated = (
                    workspace[: m * q.in_features * 2]
                    .view(torch.bfloat16)
                    .view(m, q.in_features)
                )
                self.programs["swiglu"](
                    _pointer(source),
                    _pointer(source),
                    _pointer(activated),
                    m * q.in_features,
                    current_cuda_stream(),
                )
                source = activated
                workspace = workspace[activation_bytes:]
            if (
                config.mode == "a16"
                and "dequant" in self.programs
                and (
                    m >= MXFP8_A16_DEQUANT_MIN_ROWS or self.device_capability == (8, 9)
                )
            ):
                from ._dequant import DEQUANT_BLOCK_K, DEQUANT_BLOCK_R

                k = q.in_features
                weight = (
                    workspace[: q.out_features * k * 2]
                    .view(torch.bfloat16)
                    .view(q.out_features, k)
                )
                self.programs["dequant"][
                    (
                        triton.cdiv(q.out_features, DEQUANT_BLOCK_R),
                        triton.cdiv(k, DEQUANT_BLOCK_K),
                        1,
                    )
                ](
                    values,
                    scale_bytes,
                    weight,
                    q.out_features,
                    1 if scales.ndim == 3 else 0,
                    k,
                    DEQUANT_BLOCK_R,
                    DEQUANT_BLOCK_K,
                    q.padded_in_features,
                )
                torch.mm(
                    source.view(m, q.in_features),
                    weight.t(),
                    out=out.view(m, q.out_features),
                )
                return out
            if config.mode == "a16" and config.a16_backend == "simt_gemv":
                src_2d = source if source.ndim == 2 else source.view(m, q.in_features)
                if config.split_k is not None and config.split_k < 0:
                    self.programs["gemm"](
                        src_2d,
                        values,
                        scale_bytes,
                        out.view(m, q.out_features),
                        workspace,
                        self.tc_flags,
                        cuda_stream_to_int(stream),
                        linear_scales=(scales.ndim == 3),
                    )
                else:
                    self.programs["gemm"](
                        src_2d,
                        values,
                        scale_bytes,
                        out.view(m, q.out_features),
                        cuda_stream_to_int(stream),
                        linear_scales=(scales.ndim == 3),
                    )
                return out
            if config.mode == "a16" and config.a16_backend == "tc_gemv":
                src_2d = source if source.ndim == 2 else source.view(m, q.in_features)
                uses_dsmem = getattr(self.programs["gemm"], "use_dsmem", False)
                if q.recipe in ("nvfp4", "mxfp4"):
                    if q.rmsnorm_weight_dtype is not None:
                        self.programs["gemm"](
                            src_2d,
                            values,
                            scale_bytes,
                            global_scale if nvfp4_weight else None,
                            out.view(m, q.out_features),
                            workspace
                            if (config.split_k > 1 and not uses_dsmem)
                            else None,
                            None if uses_dsmem else self.tc_flags,
                            stream,
                            rmsnorm_weight=rmsnorm_weight,
                            rmsnorm_eps=eps_value,
                        )
                    else:
                        self.programs["gemm"](
                            src_2d,
                            values,
                            scale_bytes,
                            global_scale if nvfp4_weight else None,
                            out.view(m, q.out_features),
                            workspace
                            if (config.split_k > 1 and not uses_dsmem)
                            else None,
                            None if uses_dsmem else self.tc_flags,
                            cuda_stream_to_int(stream),
                        )
                elif q.recipe in PRQ_DENSE_CODECS:
                    self.programs["gemm"](
                        src_2d,
                        values,
                        scale_bytes,
                        out.view(m, q.out_features),
                        workspace if (config.split_k > 1 and not uses_dsmem) else None,
                        None if uses_dsmem else self.tc_flags,
                        cuda_stream_to_int(stream),
                        global_scale if has_weight_global_scale else None,
                    )
                else:
                    self.programs["gemm"](
                        src_2d,
                        values,
                        scale_bytes,
                        out.view(m, q.out_features),
                        workspace if (config.split_k != 1 and not uses_dsmem) else None,
                        None if uses_dsmem else self.tc_flags,
                        cuda_stream_to_int(stream),
                        linear_scales=(scales.ndim == 3),
                    )
                return out
            if config.mode == "a16":
                import cutlass
                import cutlass.cute as cute

                _, _, slices = effective_a16_config(q, config)
                target = (
                    out
                    if slices == 1
                    else workspace[: self.required_workspace].view(torch.float32)
                )
                self.programs["gemm"](
                    source.view(m, q.in_features),
                    values,
                    self.iq2_lut if q.recipe in IQ2_CODECS else scale_bytes,
                    scale_bytes,
                    target,
                    global_scale if has_weight_global_scale else self.alpha_one,
                    cuda_stream_to_int(stream),
                )
                if slices > 1:
                    self.programs["reduce"](
                        make_ptr(
                            cutlass.Float32,
                            target.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        make_ptr(
                            cutlass.BFloat16,
                            out.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        m,
                        current_cuda_stream(),
                    )
                return out
            sf_start, alpha_start, partial_start, needed = self.offsets
            activation_k = q.padded_in_features // (2 if fp4 else 1)
            packed_values = workspace[: m * activation_k].view(
                torch.uint8 if fp4 else torch.float8_e4m3fn
            )
            scale_size = (
                triton.cdiv(m, 128)
                * triton.cdiv(q.padded_in_features // group, 4)
                * 512
            )
            packed_scales = workspace[sf_start : sf_start + scale_size]
            alpha = workspace[alpha_start : alpha_start + 4].view(torch.float32)
            partials = workspace[partial_start:needed].view(torch.float32)
            self.programs["quantize"](
                source,
                packed_values,
                packed_scales,
                activation_scale if nvfp4_act else alpha,
                global_scale
                if has_weight_global_scale
                else self.alpha_one
                if nvfp4_act
                else alpha,
                alpha,
                m,
            )
            from b12x._lib.intrinsics.reference import (
                as_grouped_scale_view,
                as_grouped_scale_view_mx,
            )

            scale_view = (
                as_grouped_scale_view if nvfp4_act else as_grouped_scale_view_mx
            )(packed_scales.view(1, -1), m, q.padded_in_features)
            core.run(
                (packed_values.view(m, activation_k, 1), scale_view),
                (
                    values.view(q.out_features, stored_k, 1),
                    scales if nvfp4_weight else scales.view(torch.float8_e8m0fnu),
                ),
                out=out.view(m, q.out_features, 1),
                alpha=alpha,
                stream=stream,
                split_k_workspace=partials,
            )
            return out


def _plan_bf16(query: BlockscaledQuery, *, invocation=FrozenMapping(), override=None):
    if not isinstance(query, BlockscaledQuery):
        raise TypeError("packed BF16 plan requires BlockscaledQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("packed invocation semantics belong in BlockscaledQuery")
    lowerings = {}

    def inner(config, device):
        key = (config, device.identity)
        if key not in lowerings:
            lowerings[key] = (
                (None, None)
                if config.mode == "a16"
                else (
                    _dense_lowering(query, config, device),
                    _short_dense_lowering(query, config, device),
                )
            )
        return lowerings[key]

    def compile_jobs(config, device):
        p, short = inner(config, device)
        return (
            CompileJob.create(
                "b12x.gemm.blockscaled._preparation:compile_packed",
                _compile_query_payload(query),
                config.to_dict(),
                None if p is None else p.to_dict(),
                None if short is None else short.to_dict(),
                CompileJob.DEVICE_ORDINAL,
                device.identity.sm_count,
                device.identity.compute_capability,
            ),
        )

    def _uses_tc_gemv_dsmem(config, ordinal):
        if (
            config.mode != "a16"
            or config.a16_backend != "tc_gemv"
            or query.recipe not in ("nvfp4", "mxfp4", "mxfp8")
            or config.split_k <= 1
        ):
            return False
        if query.recipe in ("nvfp4", "mxfp4"):
            from ._nvfp4_tc_gemv import _nvfp4_tc_gemv_auto_dsmem

            return _nvfp4_tc_gemv_auto_dsmem(
                ordinal,
                query.out_features,
                config.split_k,
                config.tile_n or 16,
                max_rows=query.num_tokens,
                warps=config.mma_warps or 4,
                padded_k=query.padded_in_features,
            )
        if query.recipe == "mxfp8" and config.tc_gemv_dsmem is not None:
            return bool(config.tc_gemv_dsmem)
        from ._mxfp8_tc_gemv import _mxfp8_tc_gemv_auto_dsmem

        return _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            query.out_features,
            config.split_k,
            config.tile_n or 16,
            max_rows=query.num_tokens,
            warps=config.mma_warps or 8,
            in_features=query.in_features,
            padded_k=query.padded_in_features,
        )

    planned_needed: dict[tuple[object, int], int] = {}

    def memory(config, device):
        from b12x.preparation import current_plan, current_prepared_state

        uses_dsmem = _uses_tc_gemv_dsmem(config, device.ordinal)
        needed = (
            _activation_bytes(query, config)
            if uses_dsmem
            else _workspace_bytes(query, config, device.identity)
        )
        planned_needed[(config, device.ordinal)] = needed
        scratch = (
            (
                scratch_buffer_spec(
                    "blockscaled.scratch",
                    nbytes=needed,
                    device=torch.device("cuda", device.ordinal),
                ),
            )
            if needed and query.workspace_form == "provided"
            else ()
        )
        persistent = []
        owned = (
            (needed if query.workspace_form == "owned" else 0)
            if uses_dsmem
            else _owned_bytes(query, config, device.identity)
        )
        if owned:
            existing = current_prepared_state()
            resident = 0 if existing is None else min(owned, existing.owned_nbytes)
            persistent.append(
                PersistentMemory(("blockscaled.owned", current_plan()), owned, resident)
            )
        if (
            (query.recipe == "mxfp8" or query.recipe in DENSE_BLOCK_CODECS)
            and query.global_scale_kind == "none"
            and (
                config.mode == "a16"
                or query.recipe == "nrv2"
                or functional_mxfp8_quantization(query, config)
            )
        ):
            resident = _module__lib_dense_gemm_buffers.alpha_one_resident(
                torch.device("cuda", device.ordinal)
            )
            persistent.append(
                PersistentMemory(
                    ("dense.alpha_one", device.ordinal),
                    4,
                    0
                    if resident is None
                    else resident.numel() * resident.element_size(),
                )
            )
        if query.recipe in IQ2_CODECS:
            from b12x._lib.quant.iq2_xs import iq2_xs_execution_lut_resident

            selectors = config.tile_n != 4
            resident = iq2_xs_execution_lut_resident(
                torch.device("cuda", device.ordinal),
                selectors=selectors,
                codec=query.recipe,
            )
            persistent.append(
                PersistentMemory(
                    ("iq2.execution_lut", device.ordinal, query.recipe, selectors),
                    dense_block_codec(query.recipe).lut_bytes(selectors=selectors),
                    0
                    if resident is None
                    else resident.numel() * resident.element_size(),
                )
            )
        return MemoryRequirements(scratch, tuple(persistent))

    def materialize(selection, device):
        config = selection.config
        p, short = inner(config, device)
        programs = compile_packed(
            _compile_query_payload(query),
            config.to_dict(),
            None if p is None else p.to_dict(),
            None if short is None else short.to_dict(),
            device.ordinal,
            device.identity.sm_count,
            device.identity.compute_capability,
        )
        load_programs(programs)
        resolved_device = torch.device("cuda", device.ordinal)
        core = (
            None
            if p is None
            else _module__lib_dense_gemm_preparation._DenseExecutionState(
                p,
                resolved_device,
                programs["gemm"],
                programs.get("reduce"),
                _module__lib_dense_gemm_buffers._cached_alpha_one(resolved_device)
                if p.alpha_is_one
                else None,
            )
        )
        short_core = (
            None
            if short is None
            else _module__lib_dense_gemm_preparation._DenseExecutionState(
                short,
                resolved_device,
                programs["short_gemm"],
                programs.get("short_reduce"),
                _module__lib_dense_gemm_buffers._cached_alpha_one(resolved_device)
                if short.alpha_is_one
                else None,
            )
        )
        offsets = (
            None
            if config.mode == "a16" or functional_mxfp8_quantization(query, config)
            else _quantized_layout(query, config, device.identity)
        )
        gemm_uses_dsmem = bool(
            config.mode == "a16"
            and config.a16_backend == "tc_gemv"
            and query.recipe in ("nvfp4", "mxfp4", "mxfp8")
            and config.split_k > 1
            and getattr(programs.get("gemm"), "use_dsmem", False)
        )
        needed = (
            _activation_bytes(query, config)
            if gemm_uses_dsmem
            else _workspace_bytes(query, config, device.identity)
        )
        is_tc_gemv_split = (
            config.mode == "a16"
            and config.a16_backend == "tc_gemv"
            and config.split_k > 1
        )
        if query.workspace_form == "provided":
            if query.workspace_nbytes is not None:
                if query.workspace_nbytes < needed:
                    if is_tc_gemv_split and not gemm_uses_dsmem:
                        raise RuntimeError(
                            f"{query.recipe.upper()} TC-GEMV DSMEM cluster launch failed live occupancy "
                            f"validation and requires {needed} workspace bytes, but caller supplied "
                            f"{query.workspace_nbytes}; retry with B12X_TC_GEMV_DSMEM_SPLIT=0"
                        )
                    raise RuntimeError(
                        f"{query.recipe.upper()} blockscaled plan requires {needed} workspace bytes, "
                        f"but caller supplied {query.workspace_nbytes}"
                    )
            else:
                budget = planned_needed.get((config, device.ordinal))
                if (budget is not None and needed > budget) or (
                    budget is None
                    and is_tc_gemv_split
                    and _uses_tc_gemv_dsmem(config, device.ordinal)
                    and not gemm_uses_dsmem
                ):
                    if is_tc_gemv_split and not gemm_uses_dsmem:
                        raise RuntimeError(
                            f"{query.recipe.upper()} TC-GEMV DSMEM cluster launch failed live occupancy "
                            "validation after planning insufficient split-K scratch; retry with "
                            "B12X_TC_GEMV_DSMEM_SPLIT=0"
                        )
                    raise RuntimeError(
                        f"{query.recipe.upper()} blockscaled plan requires {needed} workspace bytes "
                        f"after planning {budget}"
                    )
        workspace = bases = existing = None
        if query.workspace_form == "owned":
            from b12x.preparation import current_prepared_state

            existing = current_prepared_state()
            if needed:
                previous = None if existing is None else existing.workspace
                if (
                    previous is not None
                    and previous.numel() >= needed
                    and previous.device == resolved_device
                ):
                    workspace = previous
                else:
                    workspace = torch.empty(
                        needed, dtype=torch.uint8, device=resolved_device
                    )
            if functional_mxfp8_quantization(query, config):
                from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_bases

                previous = None if existing is None else existing.mxfp8_bases
                if (
                    previous is not None
                    and previous[0].shape
                    == (query.num_tokens, query.padded_in_features)
                    and previous[0].device == resolved_device
                ):
                    bases = previous
                else:
                    bases = empty_mxfp8_rows_bases(
                        query.num_tokens,
                        query.padded_in_features,
                        num_groups=1,
                        device=resolved_device,
                        initialize_scales=False,
                    )
        lut = None
        if query.recipe in IQ2_CODECS:
            from b12x._lib.quant.iq2_xs import iq2_xs_execution_lut

            lut = iq2_xs_execution_lut(
                resolved_device,
                prepare=True,
                selectors=config.tile_n != 4,
                codec=query.recipe,
            )
        # Split-K completion flags live inside the caller/owned scratch
        # workspace and are zeroed per launch on the active stream, so
        # concurrent multi-stream projections with identical shapes never alias.
        # Keep ``tc_flags = None`` on ``_PackedExecutionState`` for callers that
        # forward ``(workspace, state.tc_flags, stream)`` to ``compile_*_tc_gemv*``.
        return _PackedExecutionState(
            query,
            config,
            resolved_device,
            programs,
            core,
            _module__lib_dense_gemm_buffers._cached_alpha_one(resolved_device)
            if (query.recipe == "mxfp8" or query.recipe in DENSE_BLOCK_CODECS)
            and query.global_scale_kind == "none"
            and (config.mode == "a16" or query.recipe == "nrv2")
            else None,
            offsets,
            needed,
            workspace,
            bases,
            short_core,
            lut,
            None,
            device.identity.compute_capability,
            (
                existing._owner
                if existing is not None
                else _module__lib_dense_gemm_buffers._OwnedWorkspace()
            ),
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=True,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
    )


def _mxfp8_weight_view(scales, n, k, device):
    from b12x._lib.dense_gemm.layout import mxfp8_scale_view
    from b12x._lib.gating import is_sm89

    if not is_sm89(device):
        return scales
    return mxfp8_scale_view(scales, n, k, device, allow_flat=True, allow_linear=True)


def _query_bf16_from_call(
    source,
    weight,
    *,
    allow_bf16_atomic_reduction=True,
    source_activation="identity",
    swiglu_limit=None,
    round_silu=True,
    activation_mode="auto",
    activation_global_scale=None,
    out=None,
    workspace=None,
    expected_m=None,
    out_dtype=None,
    rmsnorm_weight=None,
    rmsnorm_weight_dtype=None,
):
    from ._a16 import MXFP4LinearWeight, _weight_parts
    from ._iq2_xs import IQ2XSLinearWeight

    values, scales, global_scale, fp4 = _weight_parts(weight)
    recipe = (
        weight.codec
        if isinstance(weight, IQ2XSLinearWeight)
        else "mxfp4"
        if isinstance(weight, MXFP4LinearWeight)
        else "nvfp4"
        if fp4
        else "mxfp8"
    )
    resolved_out_dtype = resolve_blockscaled_output_dtype(
        is_mxfp8_bf16=(recipe == "mxfp8"),
        out_dtype=out_dtype,
        out=out,
    )
    if not fp4 and not isinstance(weight, (MXFP4LinearWeight, IQ2XSLinearWeight)):
        _mxfp8_weight_view(
            scales, weight.out_features, weight.padded_in_features, source.device
        )
    if activation_global_scale is None:
        activation_global_scale = getattr(weight, "activation_global_scale", None)
    if source.ndim < 2 or source.dtype != torch.bfloat16:
        raise ValueError(
            "packed BF16 queries require a BF16 source with at least two dimensions"
        )
    source_width = weight.in_features * (2 if source_activation == "swiglu_bf16" else 1)
    if source.shape[-1] != source_width or values.shape[0] != weight.out_features:
        raise ValueError("packed source/weight logical geometry disagrees")
    if source.device != values.device:
        raise ValueError("packed source and weight devices differ")
    if workspace is not None and (
        workspace.dtype != torch.uint8
        or workspace.device != source.device
        or not workspace.is_contiguous()
    ):
        raise ValueError(
            "packed workspace must be contiguous uint8 storage on the source device"
        )
    resolved_rmsnorm_dtype = None
    if rmsnorm_weight is not None or rmsnorm_weight_dtype is not None:
        if recipe != "mxfp4":
            raise ValueError("rmsnorm_weight requires a packed BF16 MXFP4 weight")
    if rmsnorm_weight is not None:
        inferred = _validate_rmsnorm_weight_tensor(
            rmsnorm_weight,
            in_features=weight.in_features,
            device=source.device,
        )
        if rmsnorm_weight_dtype is not None:
            named = _normalize_rmsnorm_dtype_name(rmsnorm_weight_dtype)
            if named != inferred:
                raise ValueError(
                    "rmsnorm_weight dtype conflicts with rmsnorm_weight_dtype"
                )
        resolved_rmsnorm_dtype = inferred
    elif rmsnorm_weight_dtype is not None:
        resolved_rmsnorm_dtype = _normalize_rmsnorm_dtype_name(
            rmsnorm_weight_dtype
        )
    return BlockscaledQuery(
        recipe=recipe,
        num_tokens=source.numel() // source_width,
        in_features=weight.in_features,
        padded_in_features=weight.padded_in_features,
        out_features=weight.out_features,
        output_dtype=str(resolved_out_dtype).removeprefix("torch."),
        activation_mode=activation_mode,
        source_activation=source_activation,
        swiglu_limit=swiglu_limit,
        round_silu=round_silu,
        allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
        activation_scale_available=activation_global_scale is not None,
        global_scale_kind=(
            weight.global_scale_kind
            if fp4
            else ("multiplier" if global_scale is not None else "none")
        ),
        source_contiguous=source.is_contiguous(),
        source_aligned=(
            source.data_ptr() % 16 == 0
            and (
                source.is_contiguous()
                or (
                    source.ndim == 2
                    and source.stride(1) == 1
                    and source.stride(0) % 8 == 0
                )
            )
        ),
        output_mode="functional" if out is None else "provided",
        workspace_form="owned" if workspace is None else "provided",
        workspace_nbytes=None if workspace is None else workspace.numel(),
        expected_m=expected_m,
        rmsnorm_weight_dtype=resolved_rmsnorm_dtype,
    )


def _fixed_lowering(query, device):
    from b12x.gemm._preparation import _configured_lowering
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING
    from ._linear import _use_block_fp8_recipe

    recipe = query.recipe
    use_block = False
    if recipe == "tensor_fp8":
        use_block = _use_block_fp8_recipe(
            live_m=query.max_rows,
            expected_m=query.expected_m or query.max_rows,
            out_features=query.out_features,
            padded_in_features=query.padded_in_features,
            sm_count=device.identity.sm_count,
        )
        recipe = "block_fp8" if use_block else "tensor_fp8"
    expected_m = query.expected_m
    if query.recipe == "block_fp8" and expected_m is not None:
        # Dense scheduling uses this bound to select single-row load/store paths.
        expected_m = max(expected_m, query.max_rows)
    inner = DenseGemmQuery(
        recipe=recipe,
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype=query.output_dtype,
        batch=1,
        max_rows=query.max_rows,
        in_features=query.padded_in_features,
        out_features=query.out_features,
        output_mode="functional",
        alpha_mode=query.alpha_mode,
        expected_m=expected_m,
        # This fixed functional wrapper has no partials reservation.
        overrides=(
            FrozenMapping({"_split_k_slices_override": 1})
            if recipe == "mxfp8" and device.identity.compute_capability == (8, 9)
            else FrozenMapping()
        ),
    )
    return (
        _configured_lowering(
            inner, DENSE_TUNING.default_config(inner, device.identity), device.identity
        ),
        use_block,
    )


def _fixed_pdl_key(query_payload, lowering_payload, ordinal, sm_count):
    del query_payload, sm_count
    tiler = (
        lowering_payload.get("mma_tiler_mn")
        if isinstance(lowering_payload, Mapping)
        else None
    )
    if tiler is not None and tuple(tiler) != (128, 256):
        return ()
    return (prefill_128x256_pdl_enabled(ordinal),)


@program_cache(scope="preparation", context_key=_fixed_pdl_key)
def compile_fixed(query_payload, lowering_payload, ordinal, sm_count):
    from ._tuning import FixedBlockscaledQuery

    query = FixedBlockscaledQuery(**dict(query_payload))
    with torch.cuda.device(ordinal):
        programs = dict(
            _module__lib_dense_gemm_preparation._compile_dense_lowering(
                lowering_payload, ordinal
            )
        )
        if (
            query.call_kind == "packed"
            and query.recipe == "mxfp8"
            and query.input_dtype == "float16"
        ):
            from b12x._lib.quant import mxfp8_rows

            rows = query.expected_m or query.max_rows
            subgroup = 8 if rows <= 8 else mxfp8_rows._WARP_SUBGROUP_WIDTH
            threads = 128 if rows <= 8 else mxfp8_rows._THREADS
            programs["quantize"] = mxfp8_rows._get_compiled_mxfp8_rows_quant(
                query.padded_in_features,
                torch.float16,
                subgroup,
                threads,
                "linear",
                device_ordinal=ordinal,
                sm_count=sm_count,
            )
        return programs


@dataclass(frozen=True)
class _FixedExecutionState:
    query: object
    device: torch.device
    dense: object
    quantizer: object | None
    unit_scale: torch.Tensor | None
    use_block: bool
    gemv: object | None = None

    def _check(self, source, weight, output_dtype, *, serialized=False):
        q = self.query
        if (
            source.ndim != 2
            or source.device != self.device
            or source.dtype != getattr(torch, q.input_dtype)
        ):
            raise ValueError(
                "fixed source layout/dtype/device differs from preparation"
            )
        expected_k = (
            q.in_features // 2
            if serialized and q.recipe in ("nvfp4", "mxfp4")
            else q.in_features
        )
        if source.shape[1] != expected_k or source.shape[0] > q.max_rows:
            raise ValueError(
                "fixed execution exceeds its planned M capacity or logical K"
            )
        if q.expected_m is not None and source.shape[0] not in (0, q.max_rows):
            raise ValueError(
                "fixed execution requires its exact planned nonempty M and logical K"
            )
        weight_k = (
            q.padded_in_features // 2
            if serialized and q.recipe in ("nvfp4", "mxfp4")
            else q.padded_in_features
        )
        if weight.device != self.device or weight.shape != (q.out_features, weight_k):
            raise ValueError("fixed weight geometry/device differs from preparation")
        if output_dtype != getattr(torch, q.output_dtype):
            raise ValueError("fixed output dtype differs from preparation")

    def run_serialized(
        self,
        lhs_values,
        lhs_scale_storage,
        rhs_values,
        rhs_scale_storage,
        alpha,
        *,
        ab_dtype,
        sf_dtype,
        c_dtype,
        sf_vec_size,
        block_fp8,
        stream,
        out=None,
        workspace=None,
    ):
        from ._a16 import _stream_context, scale_storage
        from b12x._lib.intrinsics.reference import (
            as_grouped_scale_view,
            as_grouped_scale_view_mx,
        )
        from b12x.gemm._tuning import DenseGemmQuery, operand_options

        q = self.query
        if q.call_kind != "serialized":
            raise ValueError("execution does not prepare serialized operands")
        self._check(lhs_values, rhs_values, getattr(torch, c_dtype), serialized=True)
        expected = {
            "nvfp4": ("float4_e2m1fn", "float8_e4m3fn", 16, False),
            "mxfp4": ("float4_e2m1fn", "float8_e8m0fnu", 32, False),
            "block_fp8": ("float8_e4m3fn", "float32", 128, True),
        }[q.recipe]
        if (ab_dtype, sf_dtype, sf_vec_size, bool(block_fp8)) != expected:
            raise ValueError("serialized operand recipe differs from preparation")
        m = lhs_values.shape[0]
        if out is not None and (
            out.shape != (m, q.out_features)
            or out.dtype != getattr(torch, c_dtype)
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "serialized output must match the prepared contiguous shape, dtype, and device"
            )
        if m == 0:
            return (
                out
                if out is not None
                else lhs_values.new_empty(
                    (0, q.out_features), dtype=getattr(torch, c_dtype)
                )
            )
        if self.gemv is not None:
            if alpha is not None:
                raise ValueError("block-FP8 GEMV requires unit alpha")
            for name, tensor, dtype, alignment in (
                ("lhs", lhs_values, torch.float8_e4m3fn, 16),
                ("rhs", rhs_values, torch.float8_e4m3fn, 16),
                ("lhs_scale", lhs_scale_storage, torch.float32, 4),
                ("rhs_scale", rhs_scale_storage, torch.float32, 4),
            ):
                if tensor.device != self.device or tensor.dtype != dtype:
                    raise ValueError(
                        f"block-FP8 GEMV {name} differs from prepared dtype/device"
                    )
                if not tensor.is_contiguous():
                    raise ValueError(f"block-FP8 GEMV {name} must be contiguous")
                if tensor.data_ptr() % alignment:
                    raise ValueError(
                        f"block-FP8 GEMV {name} must be {alignment}-byte aligned"
                    )
        with torch.cuda.device(self.device), _stream_context(stream, self.device):
            if q.recipe == "block_fp8":
                sfa, sfb = lhs_scale_storage, rhs_scale_storage
                if sfa.shape != (m, q.in_features // 128) or sfb.shape != (
                    q.out_features // 128,
                    q.in_features // 128,
                ):
                    raise ValueError(
                        "block-FP8 scale geometry differs from preparation"
                    )
                if self.gemv is not None:
                    if out is None:
                        out = torch.empty(
                            (m, q.out_features),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                    self.gemv(
                        lhs_values,
                        sfa,
                        rhs_values,
                        sfb,
                        out,
                        cuda_stream_to_int(stream),
                    )
                    return out
            else:
                view = (
                    as_grouped_scale_view
                    if q.recipe == "nvfp4"
                    else as_grouped_scale_view_mx
                )
                sfa = view(
                    scale_storage(
                        lhs_scale_storage, m, q.in_features, sf_vec_size
                    ).view(1, -1),
                    m,
                    q.in_features,
                )
                sfb = view(
                    scale_storage(
                        rhs_scale_storage, q.out_features, q.in_features, sf_vec_size
                    ).view(1, -1),
                    q.out_features,
                    q.in_features,
                )
            return self.dense.run(
                (lhs_values.view(m, lhs_values.shape[1], 1), sfa),
                (rhs_values.view(q.out_features, rhs_values.shape[1], 1), sfb),
                alpha=alpha,
                stream=stream,
                out=None if out is None else out.view(m, q.out_features, 1),
                split_k_workspace=workspace,
            )[:, :, 0]

    def run_mxfp8(
        self,
        source_values,
        weight_values,
        weight_scale_mma,
        *,
        source_scale=None,
        out_dtype,
        stream,
    ):
        from ._a16 import _stream_context, _check_tensor
        from ._linear import _pad_k, _mxfp8_scale_mma_from_input

        q = self.query
        if q.call_kind != "packed" or q.recipe != "mxfp8":
            raise ValueError("execution does not prepare this packed MXFP8 operation")
        self._check(source_values, weight_values, out_dtype)
        m, k = source_values.shape[0], q.padded_in_features
        if m == 0:
            return source_values.new_empty((0, q.out_features), dtype=out_dtype)
        with torch.cuda.device(self.device), _stream_context(stream, self.device):
            source = _pad_k(source_values, k)
            if q.input_dtype == "float16":
                if source_scale is not None:
                    raise ValueError("plain FP16 inputs do not carry activation scales")
                from b12x.gemm._shared.wo_mxfp8 import (
                    empty_mxfp8_rows_bases,
                    mxfp8_rows_from_bases,
                )

                bases = empty_mxfp8_rows_bases(
                    m, k, num_groups=1, device=self.device, initialize_scales=False
                )
                packed = mxfp8_rows_from_bases(*bases, m, k, num_groups=1)
                _check_tensor("FP16 source", source, self.device, torch.float16)
                self.quantizer(
                    source, packed.values, packed.scale_rows, packed.scale_mma
                )
                values, scales = packed.values, packed.scale_mma
            else:
                if source_scale is None:
                    raise ValueError("prequantized MXFP8 requires activation scales")
                form = (
                    "compact"
                    if source_scale.ndim == 2
                    and source_scale.shape == (m, q.in_features // 32)
                    else "mma"
                    if source_scale.ndim == 6
                    else "swizzled"
                )
                if form != q.source_scale_form:
                    raise ValueError("activation scale form differs from preparation")
                values = source
                scales = _mxfp8_scale_mma_from_input(
                    source_scale, rows=m, width=k, logical_width=q.in_features
                ).view(torch.float8_e8m0fnu)
            return self.dense.run(
                (values.view(m, k, 1), scales),
                (weight_values.view(q.out_features, k, 1), weight_scale_mma),
                stream=stream,
            )[:, :, 0]

    def run_tensor_fp8(
        self,
        source_values,
        weight_values,
        weight_scale_mma,
        weight_block_scale,
        output_scale,
        *,
        out_dtype,
        stream,
    ):
        from ._a16 import _stream_context
        from ._linear import _pad_k

        q = self.query
        if q.call_kind != "packed" or q.recipe != "tensor_fp8":
            raise ValueError("execution does not prepare tensor-FP8")
        self._check(source_values, weight_values, out_dtype)
        m, k = source_values.shape[0], q.padded_in_features
        if m == 0:
            return source_values.new_empty((0, q.out_features), dtype=out_dtype)
        with torch.cuda.device(self.device), _stream_context(stream, self.device):
            source = _pad_k(source_values, k)
            return self.dense.run(
                (
                    source.view(m, k, 1),
                    self.unit_scale[:m]
                    if self.use_block
                    else self.unit_scale[:, :, : ((m + 127) // 128)],
                ),
                (
                    weight_values.view(q.out_features, k, 1),
                    weight_block_scale if self.use_block else weight_scale_mma,
                ),
                alpha=output_scale,
                stream=stream,
            )[:, :, 0]


def _uses_block_fp8_gemv(query) -> bool:
    """Whether the small-row block-FP8 GEMV serves this fixed plan."""
    from ._block_fp8_gemv import supports

    return (
        query.recipe == "block_fp8"
        and query.call_kind == "serialized"
        and query.expected_m is not None
        and query.output_dtype == "bfloat16"
        and query.alpha_mode == "unit"
        and supports(query.max_rows, query.out_features, query.in_features)
    )


def _plan_fixed_block_fp8_gemv(query, *, invocation, override):
    from ._tuning import FIXED_TUNING

    def materialize(selection, device):
        from ._block_fp8_gemv import compile_block_fp8_gemv

        program = compile_block_fp8_gemv(
            device.ordinal, query.out_features, query.in_features
        )
        load_programs(program)
        target = torch.device("cuda", device.ordinal)
        return _FixedExecutionState(query, target, None, None, None, True, gemv=program)

    return Plan(
        shared=True,
        contract=FIXED_TUNING,
        query=query,
        invocation=FrozenMapping(invocation),
        override=override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.gemm.blockscaled._block_fp8_gemv:compile_block_fp8_gemv",
                CompileJob.DEVICE_ORDINAL,
                query.out_features,
                query.in_features,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )


def _plan_fixed(query, *, invocation=FrozenMapping(), override=None):
    from ._tuning import FIXED_TUNING

    if invocation:
        raise ValueError("fixed packed semantics belong in FixedBlockscaledQuery")
    if _uses_block_fp8_gemv(query):
        return _plan_fixed_block_fp8_gemv(
            query, invocation=invocation, override=override
        )
    cache = {}

    def lower(device):
        if device.identity not in cache:
            cache[device.identity] = _fixed_lowering(query, device)
        return cache[device.identity]

    def memory(config, device):
        from . import _linear

        p, use_block = lower(device)
        entries = []
        if p.alpha_is_one:
            resident = _module__lib_dense_gemm_buffers.alpha_one_resident(
                torch.device("cuda", device.ordinal)
            )
            entries.append(
                PersistentMemory(
                    ("dense.alpha_one", device.ordinal),
                    4,
                    0
                    if resident is None
                    else resident.numel() * resident.element_size(),
                )
            )
        if query.recipe == "tensor_fp8":
            key = ("cuda", device.ordinal, query.max_rows, query.padded_in_features)
            resident = (
                _linear._unit_activation_block_scale_resident(*key)
                if use_block
                else _linear._unit_scale_mma_resident(*key)
            )
            needed = (
                query.max_rows * (query.padded_in_features // 128) * 4
                if use_block
                else ((query.max_rows + 127) // 128)
                * ((query.padded_in_features + 127) // 128)
                * 512
            )
            entries.append(
                PersistentMemory(
                    ("tensor_fp8.unit_scale", use_block, *key),
                    needed,
                    0
                    if resident is None
                    else resident.numel() * resident.element_size(),
                )
            )
        return MemoryRequirements(persistent=tuple(entries))

    def materialize(selection, device):
        from . import _linear

        p, use_block = lower(device)
        programs = compile_fixed(
            FIXED_TUNING.encode_query(query),
            p.to_dict(),
            device.ordinal,
            device.identity.sm_count,
        )
        load_programs(programs)
        target = torch.device("cuda", device.ordinal)
        core = _module__lib_dense_gemm_preparation._DenseExecutionState(
            p,
            target,
            programs["gemm"],
            programs.get("reduce"),
            _module__lib_dense_gemm_buffers._cached_alpha_one(target)
            if p.alpha_is_one
            else None,
        )
        scale = None
        if query.recipe == "tensor_fp8":
            factory = (
                _linear._cached_unit_activation_block_scale
                if use_block
                else _linear._cached_unit_scale_mma
            )
            scale = factory(
                "cuda", device.ordinal, query.max_rows, query.padded_in_features
            )
        return _FixedExecutionState(
            query, target, core, programs.get("quantize"), scale, use_block
        )

    return Plan(
        shared=True,
        contract=FIXED_TUNING,
        query=query,
        invocation=FrozenMapping(invocation),
        override=override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.gemm.blockscaled._preparation:compile_fixed",
                FIXED_TUNING.encode_query(query),
                lower(device)[0].to_dict(),
                CompileJob.DEVICE_ORDINAL,
                device.identity.sm_count,
            ),
        ),
        _memory_requirements=memory,
        _materialize=materialize,
    )


def plan(query, *, invocation=FrozenMapping(), override=None):
    from ._tuning import FixedBlockscaledQuery
    from b12x.gemm._tuning import DenseGemmQuery

    if isinstance(query, BlockscaledQuery):
        return _plan_bf16(query, invocation=invocation, override=override)
    if isinstance(query, FixedBlockscaledQuery):
        return _plan_fixed(query, invocation=invocation, override=override)
    if isinstance(query, DenseGemmQuery):
        from b12x.gemm._preparation import plan as dense_plan

        return dense_plan(query, invocation=invocation, override=override)
    raise TypeError("unsupported blockscaled declaration query")


_HEURISTIC_PLANS = {}


def heuristic_plan(query, device):
    """Retain a default plan for a power-of-two row capacity on one device."""
    from dataclasses import replace

    if query.expected_m is not None and (
        type(query.expected_m) is not int or query.expected_m <= 0
    ):
        raise ValueError("expected_m must be positive or None")
    field = "num_tokens" if isinstance(query, BlockscaledQuery) else "max_rows"
    rows = max(1, getattr(query, field), query.expected_m or 1)
    capacity = 1 << (rows - 1).bit_length()
    query = replace(query, **{field: capacity, "expected_m": None})
    key = (torch.device(device), query)
    declaration = _HEURISTIC_PLANS.get(key)
    if declaration is None:
        declaration = replace(plan(query), _device=key[0])
        _HEURISTIC_PLANS[key] = declaration
    return declaration


@dataclass(frozen=True)
class _PackedRegimeState:
    """Exact static-shape states plus one bounded dynamic-row state."""

    capacity: _PackedExecutionState
    exact: MappingProxyType
    a16_capacity: _PackedExecutionState | None = None

    @property
    def required_workspace(self) -> int:
        return max(
            (
                self.capacity.required_workspace,
                *(state.required_workspace for state in self.exact.values()),
                *(
                    ()
                    if self.a16_capacity is None
                    else (self.a16_capacity.required_workspace,)
                ),
            )
        )

    def resolve(self, source: torch.Tensor) -> _PackedExecutionState:
        rows = source.numel() // source.shape[-1]
        if rows > self.capacity.query.num_tokens:
            raise ValueError(
                f"packed execution rows {rows} exceed capacity "
                f"{self.capacity.query.num_tokens}"
            )
        if rows in self.exact:
            return self.exact[rows]
        if self.a16_capacity is not None and rows <= self.a16_capacity.query.num_tokens:
            return self.a16_capacity
        return self.capacity


def plan_regimes(
    query: BlockscaledQuery,
    *,
    exact_m: tuple[int, ...] = (),
    a16_max_tokens: int = 0,
    invocation=FrozenMapping(),
    override=None,
):
    """Declare exact shapes and capacity fallbacks, forcing A16 up to a cutoff.

    ``a16_max_tokens`` is inclusive; zero leaves precision unconstrained by
    token count. Larger calls retain the query's activation mode.
    """
    if not isinstance(query, BlockscaledQuery):
        raise TypeError("packed regime planning requires BlockscaledQuery")
    if query.expected_m is not None:
        raise ValueError("the packed capacity query must leave expected_m unset")
    if type(a16_max_tokens) is not int or a16_max_tokens < 0:
        raise ValueError("a16_max_tokens must be a nonnegative integer")
    cutoff = min(a16_max_tokens, query.num_tokens)
    counts = tuple(
        sorted({int(rows) for rows in exact_m if 0 < int(rows) < query.num_tokens})
    )
    if len(counts) != len(tuple(exact_m)):
        raise ValueError("exact M values must be unique and below capacity")
    child_queries = {
        rows: replace(query, num_tokens=rows, expected_m=rows) for rows in counts
    }
    child_queries[query.num_tokens] = query
    if cutoff:
        child_queries[cutoff] = replace(query, num_tokens=cutoff)
        child_queries = {
            rows: replace(child, activation_mode="a16") if rows <= cutoff else child
            for rows, child in sorted(child_queries.items())
        }
    children = {
        rows: _plan_bf16(child, invocation=invocation, override=override)
        for rows, child in child_queries.items()
    }

    def assemble(states, device):
        del device
        capacity = states[query.num_tokens]
        exact = MappingProxyType({rows: states[rows] for rows in counts})
        return _PackedRegimeState(capacity, exact, states[cutoff] if cutoff else None)

    return _CompositePlan(
        component_id="gemm.blockscaled_precision",
        capacity_metadata=FrozenMapping(
            {
                "max_rows": query.num_tokens,
                "exact_m": counts,
                **({"a16_max_tokens": cutoff} if cutoff else {}),
            }
        ),
        variants=children,
        _assemble=assemble,
    )


def query_from_call(
    source,
    weight,
    *,
    source_activation="identity",
    swiglu_limit=None,
    round_silu=True,
    activation_mode="auto",
    activation_global_scale=None,
    out=None,
    workspace=None,
    expected_m=None,
    out_dtype=None,
    alpha=None,
    rmsnorm_weight=None,
    rmsnorm_weight_dtype=None,
    **options,
):
    from ._a16 import MXFP4LinearWeight, NVFP4LinearWeight
    from ._iq2_xs import IQ2XSLinearWeight
    from ._linear import MXFP8LinearWeight, TensorFP8LinearWeight
    from ._tuning import FixedBlockscaledQuery

    is_mxfp8_bf16 = (
        isinstance(weight, MXFP8LinearWeight)
        and isinstance(source, torch.Tensor)
        and source.dtype == torch.bfloat16
    )
    if (
        isinstance(weight, (NVFP4LinearWeight, MXFP4LinearWeight, IQ2XSLinearWeight))
        or is_mxfp8_bf16
    ):
        allow_bf16_atomic_reduction = options.pop("allow_bf16_atomic_reduction", True)
        if is_mxfp8_bf16:
            out_dtype_ok = out_dtype in (None, torch.bfloat16, torch.float32) and (
                out is None or out.dtype in (torch.bfloat16, torch.float32)
            )
        else:
            out_dtype_ok = out_dtype in (None, torch.bfloat16) and (
                out is None or out.dtype == torch.bfloat16
            )
        if options or alpha is not None or not out_dtype_ok:
            raise ValueError("unsupported packed BF16 declaration options")
        return _query_bf16_from_call(
            source,
            weight,
            activation_mode=activation_mode,
            source_activation=source_activation,
            swiglu_limit=swiglu_limit,
            round_silu=round_silu,
            allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
            activation_global_scale=activation_global_scale,
            out=out,
            workspace=workspace,
            expected_m=expected_m,
            out_dtype=out_dtype,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_weight_dtype=rmsnorm_weight_dtype,
        )
    if rmsnorm_weight is not None or rmsnorm_weight_dtype is not None:
        raise ValueError(
            "rmsnorm_weight requires a packed BF16 MXFP4 weight"
        )
    if source_activation != "identity" or swiglu_limit is not None or not round_silu:
        raise ValueError(
            "source activation requires a packed BF16 NVFP4 or MXFP8 projection"
        )
    if isinstance(source, tuple) and isinstance(weight, tuple) and source[0].ndim == 3:
        from b12x.gemm._tuning import query_from_call as dense_query

        recipe = dict(options)
        recipe.update(alpha=alpha, expected_m=expected_m)
        recipe.setdefault(
            "c_dtype", str(out_dtype or torch.bfloat16).removeprefix("torch.")
        )
        if workspace is not None:
            recipe["_split_k_workspace"] = workspace
        return dense_query(
            source, weight, out, entry_point="gemm.blockscaled.mm", options=recipe
        )
    if (
        out is not None
        or workspace is not None
        or activation_mode != "auto"
        or activation_global_scale is not None
    ):
        raise ValueError(
            "fixed packed wrappers do not accept A16/output/workspace constraints"
        )
    if isinstance(weight, (MXFP8LinearWeight, TensorFP8LinearWeight)):
        if options or alpha is not None:
            raise ValueError("fixed packed weights do not accept raw GEMM options")
        values = source[0] if isinstance(source, tuple) else source
        if values.ndim < 2 or values.shape[-1] != weight.in_features:
            raise ValueError("fixed packed source geometry differs from its weight")
        m = values.numel() // weight.in_features
        recipe = "mxfp8" if isinstance(weight, MXFP8LinearWeight) else "tensor_fp8"
        dtype = (
            values.dtype
            if recipe == "mxfp8" and not isinstance(source, tuple)
            else torch.bfloat16
        )
        form = "none"
        if isinstance(source, tuple):
            scales = source[1]
            form = (
                "compact"
                if scales.ndim == 2 and scales.shape == (m, weight.in_features // 32)
                else "mma"
                if scales.ndim == 6
                else "swizzled"
            )
        return FixedBlockscaledQuery(
            recipe=recipe,
            call_kind="packed",
            max_rows=m,
            in_features=weight.in_features,
            padded_in_features=weight.padded_in_features,
            out_features=weight.out_features,
            input_dtype=str(values.dtype).removeprefix("torch."),
            output_dtype=str(out_dtype or dtype).removeprefix("torch."),
            expected_m=m if expected_m is None else expected_m,
            source_scale_form=form,
        )
    if not isinstance(source, tuple) or not isinstance(weight, tuple):
        raise TypeError("fixed serialized declarations require operand pairs")
    a, sa = source
    b, sb = weight
    recipe_key = (
        options.get("ab_dtype"),
        options.get("sf_dtype"),
        options.get("sf_vec_size"),
        bool(options.get("block_fp8", False)),
    )
    recipes = {
        ("float4_e2m1fn", "float8_e4m3fn", 16, False): "nvfp4",
        ("float4_e2m1fn", "float8_e8m0fnu", 32, False): "mxfp4",
        ("float8_e4m3fn", "float32", 128, True): "block_fp8",
    }
    if (
        recipe_key not in recipes
        or a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
    ):
        raise ValueError("unsupported serialized operand recipe or storage")
    if set(options) - {"ab_dtype", "sf_dtype", "sf_vec_size", "block_fp8", "c_dtype"}:
        raise ValueError("serialized declarations reject raw GEMM launch overrides")
    recipe = recipes[recipe_key]
    k = a.shape[1] * (1 if recipe == "block_fp8" else 2)
    return FixedBlockscaledQuery(
        recipe=recipe,
        call_kind="serialized",
        max_rows=a.shape[0],
        in_features=k,
        padded_in_features=k,
        out_features=b.shape[0],
        input_dtype=str(a.dtype).removeprefix("torch."),
        output_dtype=options.get(
            "c_dtype", str(out_dtype or torch.bfloat16).removeprefix("torch.")
        ),
        expected_m=a.shape[0] if expected_m is None else expected_m,
        alpha_mode="unit" if alpha is None else "tensor",
    )
