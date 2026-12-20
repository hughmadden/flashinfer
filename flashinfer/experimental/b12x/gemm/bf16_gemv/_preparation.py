"""Metadata-only preparation and retained native unquantized projections."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.dsmem import sm120_dsmem_context_key
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ._tuning import TUNING, GemvConfig, GemvQuery


def _is_aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def query_from_call(
    x,
    weight,
    *,
    bias=None,
    out=None,
    output_dtype=None,
    alpha=1.0,
    cta_mask=None,
    use_cta_mask=False,
):
    """Capture geometry, numerical types and layout eligibility without GPU work."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("projection requires source[M,K] and weight[N,K]")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("projection operands must share a device")
    if cta_mask is not None:
        from ._tensor_core import tc_cta_mask_tiles

        if not isinstance(cta_mask, torch.Tensor):
            raise ValueError("cta_mask must be a torch.Tensor")
        if cta_mask.dtype != torch.uint8:
            raise ValueError("cta_mask must have dtype torch.uint8")
        if cta_mask.device != x.device:
            raise ValueError("cta_mask must be on the same device as source")
        if not cta_mask.is_contiguous():
            raise ValueError("cta_mask must be contiguous")
        if cta_mask.ndim != 1:
            raise ValueError("cta_mask must be a 1D tensor")
        tiles = tc_cta_mask_tiles(weight.shape[0], 16)
        if tuple(cta_mask.shape) != (tiles,):
            raise ValueError(f"cta_mask must have shape ({tiles},)")
        use_cta_mask = True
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
        alpha=alpha,
        use_cta_mask=bool(use_cta_mask),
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
        from b12x._lib.utils.device import get_active_sm_count

        return int(get_active_sm_count(ordinal))
    return 114



def _bf16_gemv_pdl_key(query_payload, config_payload, ordinal):
    from b12x._lib.sm80_pipeline import target_is_pre_hopper
    from ._tensor_core import sm89_w11a_gemv_enabled, sm89_w12d_gemv_enabled

    del query_payload, config_payload
    is_sm89 = target_is_pre_hopper()
    return (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_BF16_GEMV_PDL", default=True),
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_BF16_GEMV_PDL", default=False
        ),
        sm120_dsmem_context_key(ordinal, env_var="B12X_TC_GEMV_DSMEM_SPLIT"),
        is_sm89,
        sm89_w11a_gemv_enabled() if is_sm89 else False,
        sm89_w12d_gemv_enabled() if is_sm89 else False,
    )


@program_cache(scope="preparation", context_key=_bf16_gemv_pdl_key)
def compile_gemv(query_payload, config_payload, ordinal):
    """Compile only the selected kernel and retain its runtime launcher."""
    query = GemvQuery(**dict(query_payload))
    config = GemvConfig(**dict(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    has_alpha = query.alpha != 1.0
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
            has_alpha=has_alpha,
            prefill_tile=config.prefill_tile,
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
            query.bias_dtype,
            has_alpha=has_alpha,
            tile_n=8 if config.backend == "tc_n8" else 16,
            use_cta_mask=query.use_cta_mask,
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
            has_alpha=has_alpha,
            cols_per_cta=cols_per_cta,
        )
    return {"gemv": launcher}


def _torch_projection(x, weight, out, bias, *, alpha=1.0):
    if out.dtype == torch.float32 and x.dtype != torch.float32:
        torch.mm(x, weight.T, out_dtype=torch.float32, out=out)
        if alpha != 1.0:
            out.mul_(alpha)
        if bias is not None:
            out.add_(bias)
    elif bias is None:
        if alpha == 1.0:
            torch.mm(x, weight.T, out=out)
        else:
            torch.addmm(out, x, weight.T, beta=0.0, alpha=alpha, out=out)
    elif bias.dtype == out.dtype:
        torch.addmm(bias, x, weight.T, beta=1.0, alpha=alpha, out=out)
    else:
        if alpha == 1.0:
            torch.mm(x, weight.T, out=out)
        else:
            torch.addmm(out, x, weight.T, beta=0.0, alpha=alpha, out=out)
        out.add_(bias)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    from ._tensor_core import _tensors_byte_overlap

    return _tensors_byte_overlap(a, b)


@dataclass(frozen=True)
class _GemvCallBinding:
    """Per-call binding owning any dedicated persistent split-K flags buffer.

    Never shared on ``_GemvExecutionState`` because ``bf16_gemv.plan()`` uses
    ``Plan(shared=True)``, so distinct concurrent calls sharing a ``Plan``
    must never alias mutable split-K flag storage.
    """

    state: _GemvExecutionState
    x: torch.Tensor | None = None
    weight: torch.Tensor | None = None
    out: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    alpha: float | None = None
    workspace: torch.Tensor | None = None
    persistent_flags: torch.Tensor | None = None
    cta_mask: torch.Tensor | None = None

    def run(
        self,
        x=None,
        weight=None,
        *,
        out=None,
        bias=None,
        alpha=None,
        workspace=None,
        cta_mask=None,
    ):
        src = self.x if x is None else x
        rhs = self.weight if weight is None else weight
        if src is None or rhs is None:
            raise ValueError("bound projection call requires x and weight")
        return self.state.run(
            src,
            rhs,
            out=self.out if out is None else out,
            bias=self.bias if bias is None else bias,
            alpha=self.alpha if alpha is None else alpha,
            workspace=self.workspace if workspace is None else workspace,
            flags=self.persistent_flags,
            cta_mask=self.cta_mask if cta_mask is None else cta_mask,
        )


@dataclass(frozen=True)
class _GemvExecutionState:
    query: GemvQuery
    device: torch.device
    launcher: object
    tc_split_k: int = 1
    required_workspace: int = 0
    persistent_flags_bytes: int = 0

    def allocate_persistent_flags(self) -> torch.Tensor | None:
        """Allocate a dedicated, pre-zeroed self-resetting flags tensor for one call site."""
        if not self.persistent_flags_bytes:
            return None
        from ._tensor_core import bf16_tc_gemv_persistent_flags_enabled

        if not bf16_tc_gemv_persistent_flags_enabled():
            return None
        return torch.zeros(
            self.persistent_flags_bytes // 4,
            dtype=torch.uint32,
            device=self.device,
        )

    def bind(
        self,
        x=None,
        weight=None,
        *,
        out=None,
        bias=None,
        alpha=None,
        workspace=None,
        flags=None,
        cta_mask=None,
    ) -> _GemvCallBinding:
        """Create a per-call binding with its own dedicated persistent_flags buffer."""
        call_flags = self.allocate_persistent_flags() if flags is None else flags
        return _GemvCallBinding(
            state=self,
            x=x,
            weight=weight,
            out=out,
            bias=bias,
            alpha=alpha,
            workspace=workspace,
            persistent_flags=call_flags,
            cta_mask=cta_mask,
        )

    def prepare_call(
        self,
        x,
        weight,
        *,
        out=None,
        bias=None,
        alpha=None,
        workspace=None,
        flags=None,
        cta_mask=None,
    ) -> PreparedCall:
        """Create a PreparedCall with a non-aliased per-call persistent_flags buffer."""
        binding = self.bind(
            x,
            weight,
            out=out,
            bias=bias,
            alpha=alpha,
            workspace=workspace,
            flags=flags,
            cta_mask=cta_mask,
        )
        return PreparedCall(run=binding.run, output=out, owners=(binding,))

    def run(
        self,
        x,
        weight,
        *,
        out=None,
        bias=None,
        alpha=None,
        workspace=None,
        flags=None,
        cta_mask=None,
    ):
        from ._kernel import _validate

        query = self.query
        if alpha is not None and float(alpha) != query.alpha:
            raise ValueError("projection alpha differs from preparation")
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
        if query.use_cta_mask and out is None:
            raise ValueError(
                "masked bf16_gemv requires caller-owned out tensor (pre-filled for skipped tiles)"
            )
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
        if workspace is not None:
            if (
                workspace.dtype != torch.uint8
                or workspace.device != self.device
                or not workspace.is_contiguous()
            ):
                raise ValueError(
                    "projection workspace must be contiguous uint8 storage on the prepared device"
                )
            if self.required_workspace:
                if workspace.numel() < self.required_workspace:
                    raise ValueError(
                        f"projection workspace requires at least {self.required_workspace} bytes, "
                        f"got {workspace.numel()}"
                    )
                if not _is_aligned(workspace):
                    raise ValueError("projection workspace must be 16-byte aligned")
                if _tensors_overlap(workspace, out):
                    raise ValueError("projection workspace must not overlap output")
        _validate(x, weight, out, bias)
        if query.use_cta_mask:
            from ._tensor_core import tc_cta_mask_tiles, tc_splitk_flags_bytes

            expected_tiles = tc_cta_mask_tiles(query.out_features, 16)
            if cta_mask is None:
                raise ValueError("masked bf16_gemv requires cta_mask")
            if (
                not isinstance(cta_mask, torch.Tensor)
                or cta_mask.dtype != torch.uint8
                or cta_mask.device != self.device
                or not cta_mask.is_contiguous()
                or cta_mask.ndim != 1
                or tuple(cta_mask.shape) != (expected_tiles,)
            ):
                raise ValueError(
                    "cta_mask must be a contiguous 1D uint8 tensor on the prepared device "
                    f"with shape ({expected_tiles},)"
                )
            for name, operand in (
                ("source", x),
                ("weight", weight),
                ("bias", bias),
                ("cta_mask", cta_mask),
            ):
                if operand is not None and _tensors_overlap(out, operand):
                    raise ValueError(f"projection output must not overlap {name}")
            if workspace is not None:
                for name, operand in (
                    ("output", out),
                    ("source", x),
                    ("weight", weight),
                    ("bias", bias),
                    ("cta_mask", cta_mask),
                ):
                    if operand is not None and _tensors_overlap(workspace, operand):
                        raise ValueError(
                            f"projection workspace must not overlap {name}"
                        )
            if flags is not None:
                if (
                    not isinstance(flags, torch.Tensor)
                    or flags.dtype != torch.uint32
                    or flags.device != self.device
                    or not flags.is_contiguous()
                ):
                    raise ValueError(
                        "projection flags must be a contiguous uint32 tensor on the prepared device"
                    )
                if not (
                    flags.numel() == 0
                    or hasattr(flags, "fake_mode")
                    or flags.device.type == "meta"
                    or int(flags.data_ptr()) % 4 == 0
                ):
                    raise ValueError("projection flags must be 4-byte aligned")
                if self.tc_split_k > 1:
                    required_flags = tc_splitk_flags_bytes(
                        query.out_features, self.tc_split_k, tile_n=16
                    )
                    if flags.numel() * flags.element_size() < required_flags:
                        raise ValueError(
                            f"projection flags require at least {required_flags} bytes, "
                            f"got {flags.numel() * flags.element_size()}"
                        )
                for name, operand in (
                    ("output", out),
                    ("workspace", workspace),
                    ("source", x),
                    ("weight", weight),
                    ("bias", bias),
                    ("cta_mask", cta_mask),
                ):
                    if operand is not None and _tensors_overlap(flags, operand):
                        raise ValueError(f"projection flags must not overlap {name}")
        elif cta_mask is not None:
            raise ValueError(
                "cta_mask requires a plan prepared with use_cta_mask=True"
            )
        elif flags is not None:
            if flags.device != self.device:
                raise ValueError("projection flags must reside on the prepared device")
        if x.shape[0]:
            if query.use_cta_mask:
                if self.required_workspace:
                    scratch = (
                        workspace
                        if workspace is not None
                        else torch.empty(
                            self.required_workspace,
                            dtype=torch.uint8,
                            device=self.device,
                        )
                    )
                    from ._tensor_core import bf16_tc_gemv_persistent_flags_enabled

                    call_flags = (
                        flags
                        if (
                            flags is not None
                            and bf16_tc_gemv_persistent_flags_enabled()
                        )
                        else None
                    )
                    self.launcher(
                        x,
                        weight,
                        out,
                        bias,
                        scratch=scratch,
                        flags=call_flags,
                        alpha=query.alpha,
                        cta_mask=cta_mask,
                    )
                else:
                    self.launcher(
                        x, weight, out, bias, alpha=query.alpha, cta_mask=cta_mask
                    )
            elif self.required_workspace:
                # Callers wired through ScratchArena pass a disjoint workspace;
                # callers without a workspace allocate stream-local temporary
                # storage so concurrent streams never alias split-K buffers.
                scratch = (
                    workspace
                    if workspace is not None
                    else torch.empty(
                        self.required_workspace,
                        dtype=torch.uint8,
                        device=self.device,
                    )
                )
                from ._tensor_core import bf16_tc_gemv_persistent_flags_enabled

                # Only use persistent self-resetting flags when the caller owns
                # a dedicated per-call flags buffer (never shared on Plan state).
                call_flags = (
                    flags
                    if (flags is not None and bf16_tc_gemv_persistent_flags_enabled())
                    else None
                )
                self.launcher(
                    x,
                    weight,
                    out,
                    bias,
                    scratch=scratch,
                    flags=call_flags,
                    alpha=query.alpha,
                )
            else:
                self.launcher(x, weight, out, bias, alpha=query.alpha)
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
            from b12x._lib.scratch import scratch_buffer_spec
            from ._tensor_core import tc_gemv_auto_dsmem, tc_splitk_workspace_bytes

            tile_n = 8 if config.backend == "tc_n8" else 16
            if tile_n == 16 and tc_gemv_auto_dsmem(
                device.ordinal,
                query.max_rows,
                config.split_k,
                query.out_features,
                query.in_features,
            ):
                return MemoryRequirements()
            total = tc_splitk_workspace_bytes(
                query.max_rows, query.out_features, config.split_k, tile_n=tile_n
            )
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        "bf16_gemv.tc_splitk",
                        nbytes=total,
                        device=torch.device("cuda", device.ordinal),
                    ),
                ),
            )
        if config.backend in ("tc_streamk", "tc_streamk_n16"):
            from b12x._lib.scratch import scratch_buffer_spec
            from ._tensor_core import tc_streamk_workspace_bytes

            tile_n = 16 if config.backend == "tc_streamk_n16" else 8
            num_ctas = config.split_k * _device_sm_count(device, device.ordinal)
            total = tc_streamk_workspace_bytes(
                query.max_rows,
                query.out_features,
                query.in_features,
                num_ctas,
                tile_n=tile_n,
            )
            if not total:
                return MemoryRequirements()
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        "bf16_gemv.tc_streamk",
                        nbytes=total,
                        device=torch.device("cuda", device.ordinal),
                    ),
                ),
            )
        if config.backend in ("simt_streamk", "simt_streamk_n2", "simt_streamk_n4"):
            from b12x._lib.scratch import scratch_buffer_spec
            from ._kernel import bf16_simt_streamk_workspace_bytes

            cols_per_tile = (
                2
                if config.backend == "simt_streamk_n2"
                else 4
                if config.backend == "simt_streamk_n4"
                else 1
            )
            num_ctas = config.split_k * _device_sm_count(device, device.ordinal)
            total = bf16_simt_streamk_workspace_bytes(
                config.rows_per_tile,
                query.out_features,
                query.in_features,
                num_ctas,
                cols_per_tile=cols_per_tile,
            )
            if not total:
                return MemoryRequirements()
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        "bf16_gemv.simt_streamk",
                        nbytes=total,
                        device=torch.device("cuda", device.ordinal),
                    ),
                ),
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
        tc_split_k = 1
        required_workspace = 0
        persistent_flags_bytes = 0
        if (
            selection.config.backend in ("tc", "tc_n8")
            and selection.config.split_k > 1
            and not getattr(programs["gemv"], "use_dsmem", False)
        ):
            from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
            from ._tensor_core import (
                tc_splitk_flags_bytes,
                tc_splitk_workspace_bytes,
            )

            tile_n = 8 if selection.config.backend == "tc_n8" else 16
            tc_split_k = int(selection.config.split_k)
            required_workspace = tc_splitk_workspace_bytes(
                query.max_rows, query.out_features, tc_split_k, tile_n=tile_n
            )
            persistent_flags_bytes = max(
                128,
                align_up(
                    tc_splitk_flags_bytes(
                        query.out_features, tc_split_k, tile_n=tile_n
                    ),
                    SCRATCH_ALIGN_BYTES,
                ),
            )
        elif selection.config.backend in ("tc_streamk", "tc_streamk_n16"):
            from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
            from ._tensor_core import (
                tc_streamk_flags_bytes,
                tc_streamk_workspace_bytes,
            )

            tile_n = 16 if selection.config.backend == "tc_streamk_n16" else 8
            num_ctas = selection.config.split_k * _device_sm_count(
                device, device.ordinal
            )
            required_workspace = tc_streamk_workspace_bytes(
                query.max_rows,
                query.out_features,
                query.in_features,
                num_ctas,
                tile_n=tile_n,
            )
            if required_workspace:
                persistent_flags_bytes = max(
                    128,
                    align_up(
                        tc_streamk_flags_bytes(
                            query.out_features,
                            query.in_features,
                            num_ctas,
                            tile_n=tile_n,
                        ),
                        SCRATCH_ALIGN_BYTES,
                    ),
                )
        elif selection.config.backend in (
            "simt_streamk",
            "simt_streamk_n2",
            "simt_streamk_n4",
        ):
            from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
            from ._kernel import (
                bf16_simt_streamk_flags_bytes,
                bf16_simt_streamk_workspace_bytes,
            )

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
            required_workspace = bf16_simt_streamk_workspace_bytes(
                selection.config.rows_per_tile,
                query.out_features,
                query.in_features,
                num_ctas,
                cols_per_tile=cols_per_tile,
            )
            if required_workspace:
                persistent_flags_bytes = max(
                    128,
                    align_up(
                        bf16_simt_streamk_flags_bytes(
                            query.out_features,
                            query.in_features,
                            num_ctas,
                            cols_per_tile=cols_per_tile,
                        ),
                        SCRATCH_ALIGN_BYTES,
                    ),
                )
        return attach_programs(
            _GemvExecutionState(
                query,
                resolved,
                programs["gemv"],
                tc_split_k=tc_split_k,
                required_workspace=required_workspace,
                persistent_flags_bytes=persistent_flags_bytes,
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


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_workspace", mutates_args=("workspace",)
)
def bf16_gemv_small_n_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias, workspace=workspace)


@bf16_gemv_small_n_workspace.register_fake
def _bf16_gemv_small_n_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_out_workspace", mutates_args=("out", "workspace")
)
def bf16_gemv_small_n_out_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, workspace=workspace
    )


@bf16_gemv_small_n_out_workspace.register_fake
def _bf16_gemv_small_n_out_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op("b12x::bf16_gemv_small_n_flags", mutates_args=("flags",))
def bf16_gemv_small_n_flags(
    x: torch.Tensor,
    weight: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias, flags=flags)


@bf16_gemv_small_n_flags.register_fake
def _bf16_gemv_small_n_flags_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_out_flags", mutates_args=("out", "flags")
)
def bf16_gemv_small_n_out_flags(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, flags=flags
    )


@bf16_gemv_small_n_out_flags.register_fake
def _bf16_gemv_small_n_out_flags_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_workspace_flags", mutates_args=("workspace", "flags")
)
def bf16_gemv_small_n_workspace_flags(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias, workspace=workspace, flags=flags)


@bf16_gemv_small_n_workspace_flags.register_fake
def _bf16_gemv_small_n_workspace_flags_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_out_workspace_flags",
    mutates_args=("out", "workspace", "flags"),
)
def bf16_gemv_small_n_out_workspace_flags(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, workspace=workspace, flags=flags
    )


@bf16_gemv_small_n_out_workspace_flags.register_fake
def _bf16_gemv_small_n_out_workspace_flags_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op("b12x::bf16_gemv_masked_out", mutates_args=("out",))
def bf16_gemv_masked_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, cta_mask=cta_mask
    )


@bf16_gemv_masked_out.register_fake
def _bf16_gemv_masked_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::bf16_gemv_masked_out_workspace", mutates_args=("out", "workspace")
)
def bf16_gemv_masked_out_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, workspace=workspace, cta_mask=cta_mask
    )


@bf16_gemv_masked_out_workspace.register_fake
def _bf16_gemv_masked_out_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op("b12x::bf16_gemv_masked_out_flags", mutates_args=("out", "flags"))
def bf16_gemv_masked_out_flags(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    flags: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, flags=flags, cta_mask=cta_mask
    )


@bf16_gemv_masked_out_flags.register_fake
def _bf16_gemv_masked_out_flags_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    flags: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::bf16_gemv_masked_out_workspace_flags",
    mutates_args=("out", "workspace", "flags"),
)
def bf16_gemv_masked_out_workspace_flags(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x,
        weight,
        out=out,
        bias=bias,
        workspace=workspace,
        flags=flags,
        cta_mask=cta_mask,
    )


@bf16_gemv_masked_out_workspace_flags.register_fake
def _bf16_gemv_masked_out_workspace_flags_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    cta_mask: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None
