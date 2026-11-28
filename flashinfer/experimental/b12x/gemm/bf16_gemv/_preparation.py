"""Metadata-only preparation and retained native unquantized projections."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan
from b12x.preparation.types import plan_from_handle, require_prepared

from ._tuning import TUNING, GemvConfig, GemvQuery


def _is_aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def query_from_call(x, weight, *, bias=None, out=None, output_dtype=None):
    """Capture geometry, numerical types and layout eligibility without GPU work."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("projection requires source[M,K] and weight[N,K]")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("projection operands must share a device")
    dtype = x.dtype if output_dtype is None else output_dtype
    if out is not None:
        if output_dtype is not None and out.dtype != output_dtype:
            raise ValueError("output_dtype disagrees with caller-owned output")
        dtype = out.dtype
    query = GemvQuery(
        source_dtype=str(x.dtype).removeprefix("torch."),
        weight_dtype=str(weight.dtype).removeprefix("torch."),
        max_rows=int(x.shape[0]),
        in_features=int(x.shape[1]),
        out_features=int(weight.shape[0]),
        source_contiguous=x.is_contiguous(),
        source_aligned=_is_aligned(x),
        weight_contiguous=weight.is_contiguous(),
        weight_aligned=_is_aligned(weight),
        output_dtype=str(dtype).removeprefix("torch."),
        output_contiguous=out is None or out.is_contiguous(),
        output_aligned=out is None or _is_aligned(out),
        bias_dtype=None if bias is None else str(bias.dtype).removeprefix("torch."),
    )
    TUNING.validate_query(query, None)
    return query


def _device_sm_count(device, ordinal: int) -> int:
    ident = getattr(device, "identity", None)
    sms = (
        getattr(ident, "sm_count", None)
        if ident is not None
        else getattr(device, "sm_count", None)
    )
    if sms is not None:
        return int(sms)
    if torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
    return 114


@program_cache(scope="preparation")
def _compile_gemv_cached(query_payload, config_payload, ordinal, w11a, w12d):
    """Compile only the selected kernel and retain its runtime launcher."""
    query = GemvQuery(**dict(query_payload))
    config = GemvConfig(**dict(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    if config.backend == "torch":
        return {}
    if config.backend == "prefill":
        from ._prefill import compile_prefill

        launcher = compile_prefill(
            ordinal,
            query.max_rows,
            query.out_features,
            query.in_features,
            query.output_dtype,
        )
    elif config.backend in ("tc_streamk", "tc_streamk_n16"):
        from ._tensor_core import compile_streamk_tc_projection

        num_ctas = config.split_k * _device_sm_count(None, ordinal)
        launcher = compile_streamk_tc_projection(
            ordinal,
            query.max_rows,
            num_ctas,
            query.out_features,
            query.in_features,
            query.output_dtype,
            tile_n=16 if config.backend == "tc_streamk_n16" else 8,
            w12d=w12d,
        )
    elif config.backend in ("simt_streamk", "simt_streamk_n2", "simt_streamk_n4"):
        from ._kernel import compile_simt_streamk_projection

        cols_per_tile = (
            2
            if config.backend == "simt_streamk_n2"
            else 4
            if config.backend == "simt_streamk_n4"
            else 1
        )
        num_ctas = config.split_k * _device_sm_count(None, ordinal)
        launcher = compile_simt_streamk_projection(
            ordinal,
            config.rows_per_tile,
            cols_per_tile,
            config.block_threads,
            num_ctas,
            query.out_features,
            query.in_features,
            query.output_dtype,
            query.bias_dtype,
        )
    elif config.backend in ("tc", "tc_n8"):
        from ._tensor_core import compile_tc_projection

        launcher = compile_tc_projection(
            ordinal,
            query.max_rows,
            config.split_k,
            query.out_features,
            query.in_features,
            query.output_dtype,
            tile_n=8 if config.backend == "tc_n8" else 16,
            w11a=w11a,
        )
    else:
        from ._kernel import compile_projection

        cols_per_cta = (
            2 if config.backend == "simt_n2" else 4 if config.backend == "simt_n4" else 1
        )
        proj_backend = (
            "simt" if config.backend in ("simt_n2", "simt_n4") else config.backend
        )
        launcher = compile_projection(
            ordinal,
            proj_backend,
            config.rows_per_tile,
            query.out_features,
            query.in_features,
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
            query.bias_dtype,
            config.block_threads,
            cols_per_cta=cols_per_cta,
            w11a=w11a,
        )
    return {"gemv": launcher}


def compile_gemv(query_payload, config_payload, ordinal):
    """Compile only the selected kernel, respecting SM89 W11A/W12D toggles."""
    from b12x._lib.sm80_pipeline import target_is_pre_hopper
    from ._tensor_core import sm89_w11a_gemv_enabled, sm89_w12d_gemv_enabled

    is_sm89 = target_is_pre_hopper()
    w11a = sm89_w11a_gemv_enabled() if is_sm89 else False
    w12d = sm89_w12d_gemv_enabled() if is_sm89 else False
    return _compile_gemv_cached(query_payload, config_payload, ordinal, w11a, w12d)


compile_gemv.cache_clear = _compile_gemv_cached.cache_clear
compile_gemv.cache_info = _compile_gemv_cached.cache_info


def _torch_projection(x, weight, out, bias):
    if out.dtype == torch.float32:
        torch.mm(x, weight.T, out_dtype=torch.float32, out=out)
    elif bias is None:
        torch.mm(x, weight.T, out=out)
    else:
        torch.addmm(bias, x, weight.T, out=out)


@dataclass(frozen=True)
class _GemvExecutionState:
    query: GemvQuery
    device: torch.device
    launcher: object
    tc_scratch: torch.Tensor | None = None
    tc_flags: torch.Tensor | None = None

    def run(self, x, weight, *, out=None, bias=None):
        from ._kernel import _validate

        query = self.query
        if x.device != self.device or weight.device != self.device:
            raise ValueError("projection operands differ from the prepared device")
        if (
            x.ndim != 2
            or x.shape[1] != query.in_features
            or x.shape[0] > query.max_rows
        ):
            raise ValueError("projection source exceeds its declared geometry")
        if tuple(weight.shape) != (query.out_features, query.in_features):
            raise ValueError("projection weight geometry differs from preparation")
        if (
            str(x.dtype).removeprefix("torch.") != query.source_dtype
            or str(weight.dtype).removeprefix("torch.") != query.weight_dtype
        ):
            raise ValueError("projection operand dtypes differ from preparation")
        if (
            None if bias is None else str(bias.dtype).removeprefix("torch.")
        ) != query.bias_dtype:
            raise ValueError("projection bias differs from preparation")
        if out is None:
            out = torch.empty(
                (x.shape[0], query.out_features),
                dtype=getattr(torch, query.output_dtype),
                device=self.device,
            )
        if str(out.dtype).removeprefix("torch.") != query.output_dtype:
            raise ValueError("projection output dtype differs from preparation")
        for name, tensor in (("source", x), ("weight", weight), ("output", out)):
            if getattr(query, f"{name}_contiguous") and not tensor.is_contiguous():
                raise ValueError(f"projection {name} must retain contiguous layout")
            if getattr(query, f"{name}_aligned") and not _is_aligned(tensor):
                raise ValueError(f"projection {name} must retain 16-byte alignment")
        _validate(x, weight, out, bias)
        if x.shape[0]:
            if self.tc_scratch is not None:
                self.launcher(
                    x, weight, out, bias, scratch=self.tc_scratch, flags=self.tc_flags
                )
            else:
                self.launcher(x, weight, out, bias)
        return out


def plan(query: GemvQuery, *, invocation=FrozenMapping(), override=None) -> Plan:
    if not isinstance(query, GemvQuery):
        raise TypeError("projection plan requires GemvQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("projection invocation semantics belong in GemvQuery")
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, device):
        if config.backend == "torch":
            return ()
        return (
            CompileJob.create(
                "b12x.gemm.bf16_gemv._preparation:compile_gemv",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        TUNING.validate_config(query, config, device)
        if config.backend in ("tc", "tc_n8") and config.split_k > 1:
            from ._tensor_core import (
                _TC_SPLITK_BUFFERS,
                tc_splitk_flags_bytes,
                tc_splitk_scratch_bytes,
            )

            tile_n = 8 if config.backend == "tc_n8" else 16
            m_tile_rows = 16 if tile_n == 8 else 8
            m_tiles = (query.max_rows + m_tile_rows - 1) // m_tile_rows
            total = tc_splitk_scratch_bytes(
                query.max_rows, query.out_features, config.split_k, tile_n=tile_n
            ) + tc_splitk_flags_bytes(
                query.out_features, config.split_k, tile_n=tile_n
            )
            key = (
                device.ordinal,
                query.out_features,
                query.in_features,
                m_tiles,
                config.split_k,
                tile_n,
            )
            resident = total if key in _TC_SPLITK_BUFFERS else 0
            return MemoryRequirements(
                (),
                (PersistentMemory(("bf16_gemv.tc_splitk", *key), total, resident),),
            )
        if config.backend in ("tc_streamk", "tc_streamk_n16"):
            from ._tensor_core import (
                _TC_STREAMK_BUFFERS,
                _streamk_geometry,
                tc_streamk_flags_bytes,
                tc_streamk_scratch_bytes,
            )

            tile_n = 16 if config.backend == "tc_streamk_n16" else 8
            num_ctas = config.split_k * _device_sm_count(device, device.ordinal)
            _, _, eff_ctas, _, _, max_contrib = _streamk_geometry(
                query.out_features, query.in_features, num_ctas, tile_n=tile_n
            )
            if max_contrib <= 1:
                return MemoryRequirements()
            m_tile_rows = 16 if tile_n == 8 else 8
            m_tiles = (query.max_rows + m_tile_rows - 1) // m_tile_rows
            total = tc_streamk_scratch_bytes(
                query.max_rows,
                query.out_features,
                query.in_features,
                num_ctas,
                tile_n=tile_n,
            ) + tc_streamk_flags_bytes(
                query.out_features, query.in_features, num_ctas, tile_n=tile_n
            )
            key = (
                device.ordinal,
                query.out_features,
                query.in_features,
                m_tiles,
                eff_ctas,
                tile_n,
            )
            resident = total if key in _TC_STREAMK_BUFFERS else 0
            return MemoryRequirements(
                (),
                (PersistentMemory(("bf16_gemv.tc_streamk", *key), total, resident),),
            )
        if config.backend in ("simt_streamk", "simt_streamk_n2", "simt_streamk_n4"):
            from ._kernel import (
                _BF16_SIMT_STREAMK_BUFFERS,
                _bf16_simt_streamk_geometry,
                bf16_simt_streamk_flags_bytes,
                bf16_simt_streamk_scratch_bytes,
            )

            cols_per_tile = (
                2
                if config.backend == "simt_streamk_n2"
                else 4
                if config.backend == "simt_streamk_n4"
                else 1
            )
            num_ctas = config.split_k * _device_sm_count(device, device.ordinal)
            _, _, eff_ctas, _, _, max_contrib = _bf16_simt_streamk_geometry(
                query.out_features,
                query.in_features,
                num_ctas,
                cols_per_tile=cols_per_tile,
            )
            if max_contrib <= 1:
                return MemoryRequirements()
            total = bf16_simt_streamk_scratch_bytes(
                config.rows_per_tile,
                query.out_features,
                query.in_features,
                num_ctas,
                cols_per_tile=cols_per_tile,
            ) + bf16_simt_streamk_flags_bytes(
                query.out_features,
                query.in_features,
                num_ctas,
                cols_per_tile=cols_per_tile,
            )
            key = (
                device.ordinal,
                query.out_features,
                query.in_features,
                config.rows_per_tile,
                eff_ctas,
                cols_per_tile,
            )
            resident = total if key in _BF16_SIMT_STREAMK_BUFFERS else 0
            return MemoryRequirements(
                (),
                (PersistentMemory(("bf16_gemv.simt_streamk", *key), total, resident),),
            )
        return MemoryRequirements()

    def materialize(selection, device):
        if selection.config.backend == "torch":
            return _GemvExecutionState(
                query, torch.device("cuda", device.ordinal), _torch_projection
            )
        programs = compile_gemv(
            compile_query,
            TUNING.encode_config(selection.config),
            device.ordinal,
        )
        load_programs(programs)
        resolved = torch.device("cuda", device.ordinal)
        tc_scratch = tc_flags = None
        if selection.config.backend in ("tc", "tc_n8") and selection.config.split_k > 1:
            from ._tensor_core import tc_splitk_buffers

            tile_n = 8 if selection.config.backend == "tc_n8" else 16
            tc_scratch, tc_flags = tc_splitk_buffers(
                resolved,
                query.max_rows,
                query.out_features,
                query.in_features,
                selection.config.split_k,
                tile_n=tile_n,
            )
        elif selection.config.backend in ("tc_streamk", "tc_streamk_n16"):
            from ._tensor_core import _streamk_geometry, tc_streamk_buffers

            tile_n = 16 if selection.config.backend == "tc_streamk_n16" else 8
            num_ctas = selection.config.split_k * _device_sm_count(
                device, device.ordinal
            )
            _, _, _, _, _, max_contrib = _streamk_geometry(
                query.out_features, query.in_features, num_ctas, tile_n=tile_n
            )
            if max_contrib > 1:
                tc_scratch, tc_flags = tc_streamk_buffers(
                    resolved,
                    query.max_rows,
                    query.out_features,
                    query.in_features,
                    num_ctas,
                    tile_n=tile_n,
                )
        elif selection.config.backend in (
            "simt_streamk",
            "simt_streamk_n2",
            "simt_streamk_n4",
        ):
            from ._kernel import _bf16_simt_streamk_geometry, bf16_simt_streamk_buffers

            cols_per_tile = (
                2
                if selection.config.backend == "simt_streamk_n2"
                else 4
                if selection.config.backend == "simt_streamk_n4"
                else 1
            )
            num_ctas = selection.config.split_k * _device_sm_count(
                device, device.ordinal
            )
            _, _, _, _, _, max_contrib = _bf16_simt_streamk_geometry(
                query.out_features,
                query.in_features,
                num_ctas,
                cols_per_tile=cols_per_tile,
            )
            if max_contrib > 1:
                tc_scratch, tc_flags = bf16_simt_streamk_buffers(
                    resolved,
                    selection.config.rows_per_tile,
                    query.out_features,
                    query.in_features,
                    num_ctas,
                    cols_per_tile=cols_per_tile,
                )
        return attach_programs(
            _GemvExecutionState(
                query, resolved, programs["gemv"], tc_scratch, tc_flags
            ),
            programs,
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


@torch.library.custom_op("b12x::bf16_gemv_small_n", mutates_args=())
def bf16_gemv_small_n(
    x: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias)


@bf16_gemv_small_n.register_fake
def _bf16_gemv_small_n_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op("b12x::bf16_gemv_small_n_out", mutates_args=("out",))
def bf16_gemv_small_n_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias
    )


@bf16_gemv_small_n_out.register_fake
def _bf16_gemv_small_n_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None
