"""Compile jobs and caller-owned bindings for split normalization."""

from dataclasses import dataclass
import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from ._tuning import Query, Config, TUNING

_DEFAULT_FUSED_GRID = True


@program_cache(scope="preparation")
def compile_norm(payload, pdl, ordinal, fused_grid: bool = _DEFAULT_FUSED_GRID):
    from ._kernels import compile_fused_mla_norm_mxfp8, mla_norm_mxfp8_kernel

    query = Query(**dict(payload))
    has_pdl_hw = torch.cuda.get_device_capability(ordinal)[0] >= 9
    effective_pdl = bool(pdl) and has_pdl_hw
    effective_release = bool(query.release_dependents) and has_pdl_hw
    if fused_grid:
        with torch.cuda.device(ordinal):
            return compile_fused_mla_norm_mxfp8(
                q_features=query.query_features,
                kv_features=query.kv_features,
                epsilon=query.epsilon,
                min_amax=query.min_amax,
                qw_is_bf16=(query.query_weight_dtype == "bfloat16"),
                kw_is_bf16=(query.kv_weight_dtype == "bfloat16"),
                incoming_pdl=effective_pdl,
                release_dependents=effective_release,
                fuse_kv_rope=bool(query.fuse_kv_rope),
                split_angles=bool(query.split_angles),
                write_qbf=bool(query.write_qbf),
                write_scale_rows=bool(query.write_scale_rows),
                kv_rope_dim=int(query.kv_rope_dim),
                quantize_swa_kv=bool(query.quantize_swa_kv),
                write_kv_bf16=bool(query.write_kv_bf16),
                rows=int(query.rows),
            )
    q_weight_dtype = getattr(torch, query.query_weight_dtype)
    kv_weight_dtype = getattr(torch, query.kv_weight_dtype)
    rope_args = (
        (
            torch.float32,
            torch.float32,
            query.kv_rope_dim // 2,
            query.kv_rope_dim // 2,
            query.kv_rope_dim,
        )
        if query.kv_rope_dim > 0
        else (None, None, 0, 0, 0)
    )
    swa_args = (
        (torch.uint8, True, query.write_kv_bf16)
        if query.quantize_swa_kv
        else (None, False, query.write_kv_bf16)
    )
    with torch.cuda.device(ordinal):
        return mla_norm_mxfp8_kernel.warmup(
            torch.bfloat16,
            q_weight_dtype,
            kv_weight_dtype,
            torch.bfloat16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
            torch.uint8,
            query.query_features,
            query.kv_features,
            query.epsilon,
            query.min_amax,
            effective_pdl,
            effective_release,
            torch.float32 if query.fuse_kv_rope else torch.bfloat16,
            query.fuse_kv_rope,
            query.split_angles,
            query.write_qbf,
            query.write_scale_rows,
            *rope_args,
            *swa_args,
            grid=(query.rows, 2, 1),
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=effective_pdl,
        )


@dataclass(frozen=True)
class State:
    query: Query
    device: torch.device
    programmatic_serialization: bool
    program: object
    fused_grid: bool = _DEFAULT_FUSED_GRID

    def run(
        self,
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        *,
        angles=None,
        cos=None,
        sin=None,
        kv_swa_out=None,
    ):
        q = self.query
        from b12x.quantization import mxfp8

        values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
            q.rows, q.query_features
        )
        facts = [
            (projected, (q.rows, q.query_features + q.kv_features), torch.bfloat16),
            (qw, (q.query_features,), getattr(torch, q.query_weight_dtype)),
            (kw, (q.kv_features,), getattr(torch, q.kv_weight_dtype)),
            (values_base, values_shape, torch.float8_e4m3fn),
            (scale_mma_base, mma_shape, torch.uint8),
        ]
        output_facts = [
            (values_base, values_shape, torch.float8_e4m3fn),
            (scale_mma_base, mma_shape, torch.uint8),
        ]
        if q.write_qbf or query is not None:
            if query is None:
                raise ValueError("MLA normalization with write_qbf=True requires query")
            fact = (query, (q.rows, q.query_features), torch.bfloat16)
            facts.append(fact)
            output_facts.append(fact)
        if q.write_kv_bf16 or kv is not None:
            if kv is None:
                raise ValueError(
                    "MLA normalization with write_kv_bf16=True requires kv"
                )
            fact = (kv, (q.rows, q.kv_features), torch.bfloat16)
            facts.append(fact)
            output_facts.append(fact)
        if q.write_scale_rows or scale_rows_base is not None:
            if scale_rows_base is None:
                raise ValueError(
                    "MLA normalization with write_scale_rows=True requires scale_rows_base"
                )
            fact = (scale_rows_base, rows_shape, torch.uint8)
            facts.append(fact)
            output_facts.append(fact)
        if q.quantize_swa_kv or kv_swa_out is not None:
            if not q.quantize_swa_kv:
                raise ValueError(
                    "MLA normalization kv_swa_out requires quantize_swa_kv=True in Query"
                )
            if kv_swa_out is None:
                raise ValueError(
                    "MLA normalization with quantize_swa_kv=True requires kv_swa_out"
                )
            fact = (kv_swa_out, (q.rows, 528), torch.uint8)
            facts.append(fact)
            output_facts.append(fact)
        if q.fuse_kv_rope:
            if angles is None:
                raise ValueError(
                    "MLA normalization with fuse_kv_rope=True requires angles"
                )
            angles_shape = (q.rows, 64) if q.split_angles else (q.rows, 32, 2)
            facts.append((angles, angles_shape, torch.float32))
        elif angles is not None:
            raise ValueError("MLA normalization angles require fuse_kv_rope=True")
        for tensor, shape, dtype in facts:
            if (
                tensor.device != self.device
                or tensor.dtype != dtype
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "MLA normalization operand differs from its declared device, dtype, shape or alignment"
                )
        for position, (left, _, _) in enumerate(facts):
            for right, _, _ in facts[position + 1 :]:
                a, b = left.data_ptr(), right.data_ptr()
                if (
                    a < b + right.numel() * right.element_size()
                    and b < a + left.numel() * left.element_size()
                ):
                    raise ValueError(
                        "MLA normalization requires disjoint projected input, affine weights and outputs"
                    )
        if q.kv_rope_dim > 0:
            if cos is None or sin is None:
                raise ValueError(
                    "MLA normalization with kv_rope_dim > 0 requires cos and sin tensors"
                )
            half_rope = q.kv_rope_dim // 2
            for angle in (cos, sin):
                if (
                    angle.device != self.device
                    or angle.dtype != torch.float32
                    or tuple(angle.shape) != (q.rows, half_rope)
                    or angle.stride(1) != 1
                    or angle.data_ptr() % 16
                    or (angle.stride(0) * angle.element_size()) % 16
                ):
                    raise ValueError(
                        "MLA normalization KV RoPE cos/sin must be 16-byte aligned FP32 [rows, kv_rope_dim/2] tensors"
                    )
                angle_start = angle.data_ptr()
                angle_span = (
                    (q.rows - 1) * angle.stride(0) + half_rope
                ) * angle.element_size()
                for output_tensor, _, _ in output_facts:
                    out_start = output_tensor.data_ptr()
                    out_end = (
                        out_start + output_tensor.numel() * output_tensor.element_size()
                    )
                    if angle_start < out_end and out_start < angle_start + angle_span:
                        raise ValueError(
                            "MLA normalization KV RoPE angles must not overlap outputs"
                        )
            cos_stride, sin_stride = int(cos.stride(0)), int(sin.stride(0))
        else:
            if cos is not None or sin is not None:
                raise ValueError(
                    "MLA normalization cos/sin requires kv_rope_dim > 0 in Query"
                )
            cos_stride = sin_stride = 0
        if self.fused_grid:
            from ._kernels import launch_fused_mla_norm_mxfp8

            launch_fused_mla_norm_mxfp8(
                self.program,
                projected,
                qw,
                kw,
                query,
                kv,
                values_base,
                scale_rows_base,
                scale_mma_base,
                angles=angles if q.fuse_kv_rope else None,
                cos=cos,
                sin=sin,
                kv_rope_dim=q.kv_rope_dim,
                kv_swa_out=kv_swa_out if q.quantize_swa_kv else None,
            )
            return
        has_pdl_hw = torch.cuda.get_device_capability(self.device)[0] >= 9
        self.program[(q.rows, 2, 1)](
            projected,
            qw,
            kw,
            query if query is not None else projected,
            kv if kv is not None else projected,
            values_base,
            scale_rows_base if scale_rows_base is not None else scale_mma_base,
            scale_mma_base,
            q.query_features,
            q.kv_features,
            q.epsilon,
            q.min_amax,
            bool(self.programmatic_serialization) and has_pdl_hw,
            bool(q.release_dependents) and has_pdl_hw,
            angles if q.fuse_kv_rope else projected,
            q.fuse_kv_rope,
            q.split_angles,
            q.write_qbf,
            q.write_scale_rows,
            cos,
            sin,
            cos_stride,
            sin_stride,
            q.kv_rope_dim,
            kv_swa_out if q.quantize_swa_kv else None,
            q.quantize_swa_kv,
            q.write_kv_bf16,
        )


def plan(query, *, invocation=FrozenMapping(), override=None):
    if not isinstance(query, Query):
        raise TypeError("MLA normalization requires Query")
    if invocation:
        raise ValueError("MLA normalization semantics belong in Query")

    def materialize(selection, device):
        program = compile_norm(
            TUNING.encode_query(query),
            selection.config.programmatic_serialization,
            device.ordinal,
            _DEFAULT_FUSED_GRID,
        )
        load_programs(program)
        return attach_programs(
            State(
                query,
                torch.device("cuda", device.ordinal),
                selection.config.programmatic_serialization,
                program,
                fused_grid=_DEFAULT_FUSED_GRID,
            ),
            program,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        shared=True,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.quantization.mla_norm_mxfp8._preparation:compile_norm",
                TUNING.encode_query(query),
                config.programmatic_serialization,
                CompileJob.DEVICE_ORDINAL,
                _DEFAULT_FUSED_GRID,
            ),
        ),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=materialize,
    )


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared",
    mutates_args=("query", "kv", "values_base", "scale_rows_base", "scale_mma_base"),
)
def _execute(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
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
    )


@_execute.register_fake
def _fake(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_no_qbf",
    mutates_args=("kv", "values_base", "scale_rows_base", "scale_mma_base"),
)
def _execute_no_qbf(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        None,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_no_qbf.register_fake
def _fake_no_qbf(
    projected,
    qw,
    kw,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_no_scale_rows",
    mutates_args=("query", "kv", "values_base", "scale_mma_base"),
)
def _execute_no_scale_rows(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        None,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_no_scale_rows.register_fake
def _fake_no_scale_rows(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_opt",
    mutates_args=("kv", "values_base", "scale_mma_base"),
)
def _execute_opt(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    kv: torch.Tensor,
    values_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
        projected,
        qw,
        kw,
        None,
        kv,
        values_base,
        None,
        scale_mma_base,
        angles=angles,
        cos=cos,
        sin=sin,
    )


@_execute_opt.register_fake
def _fake_opt(
    projected,
    qw,
    kw,
    kv,
    values_base,
    scale_mma_base,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


@torch.library.custom_op(
    "b12x::mla_norm_mxfp8_prepared_swa",
    mutates_args=(
        "query",
        "kv",
        "values_base",
        "scale_rows_base",
        "scale_mma_base",
        "kv_swa_out",
    ),
)
def _execute_swa(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor | None,
    kv: torch.Tensor | None,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor | None,
    scale_mma_base: torch.Tensor,
    kv_swa_out: torch.Tensor,
    handle: int,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "quantization.mla_norm_mxfp8", projected.device
    )
    state.run(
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
        kv_swa_out=kv_swa_out,
    )


@_execute_swa.register_fake
def _fake_swa(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    kv_swa_out,
    handle,
    angles=None,
    cos=None,
    sin=None,
):
    pass


def run(
    projected,
    qw,
    kw,
    query,
    kv,
    values_base,
    scale_rows_base,
    scale_mma_base,
    *,
    plan,
    angles=None,
    cos=None,
    sin=None,
    kv_swa_out=None,
):
    if kv_swa_out is not None:
        _execute_swa(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            kv_swa_out,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if query is None and scale_rows_base is None:
        _execute_opt(
            projected,
            qw,
            kw,
            kv,
            values_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if query is None:
        _execute_no_qbf(
            projected,
            qw,
            kw,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    if scale_rows_base is None:
        _execute_no_scale_rows(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_mma_base,
            plan.handle,
            angles,
            cos,
            sin,
        )
        return
    _execute(
        projected,
        qw,
        kw,
        query,
        kv,
        values_base,
        scale_rows_base,
        scale_mma_base,
        plan.handle,
        angles,
        cos,
        sin,
    )


def run_swa_quant(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    *,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    eps: float = 1e-20,
    min_amax: float = 1e-4,
    q_features: int = 1280,
    kv_features: int = 512,
    write_qbf: bool = False,
    write_scale_rows: bool = False,
    write_kv_bf16: bool = False,
    split_angles: bool = True,
    kv_rope_dim: int = 0,
    out_query: torch.Tensor | None = None,
    out_kv: torch.Tensor | None = None,
    out_swa_mxfp8: torch.Tensor | None = None,
    out_encoded_bases: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """Fused Q RMSNorm+MXFP8 + KV RMSNorm+RoPE + block-32 SWA MXFP8 quantization (528 B/row)."""
    from b12x.quantization import mxfp8
    from ._kernels import mla_norm_mxfp8_kernel

    if angles is not None and (cos is not None or sin is not None):
        raise ValueError("angles and cos/sin are mutually exclusive")
    if kv_rope_dim not in (0, 64):
        raise ValueError("kv_rope_dim must be 0 or 64")
    if (cos is None) != (sin is None):
        raise ValueError("cos and sin must both be provided or both None")
    if cos is not None and kv_rope_dim == 0:
        kv_rope_dim = int(cos.shape[1]) * 2
    if kv_rope_dim > 0 and cos is None:
        raise ValueError("kv_rope_dim > 0 requires cos and sin tensors")
    if angles is not None and kv_rope_dim > 0:
        raise ValueError("angles and kv_rope_dim > 0 are mutually exclusive")

    rows = int(projected.shape[0])
    device = projected.device
    projected_c = projected.contiguous()
    values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
        rows, q_features
    )
    if out_query is not None:
        query_low = out_query
    elif write_qbf:
        query_low = torch.empty((rows, q_features), dtype=torch.bfloat16, device=device)
    else:
        query_low = projected_c[:1, :1]

    if out_kv is not None:
        kv_bf16 = out_kv
    elif write_kv_bf16:
        kv_bf16 = torch.empty((rows, kv_features), dtype=torch.bfloat16, device=device)
    else:
        kv_bf16 = projected_c

    if out_encoded_bases is not None:
        values_base, scale_rows_base, scale_mma_base = out_encoded_bases
    else:
        values_base = torch.empty(
            values_shape, dtype=torch.float8_e4m3fn, device=device
        )
        scale_rows_base = (
            torch.empty(rows_shape, dtype=torch.uint8, device=device)
            if write_scale_rows
            else torch.empty((1,), dtype=torch.uint8, device=device)
        )
        scale_mma_base = torch.empty(mma_shape, dtype=torch.uint8, device=device)

    swa_mxfp8_u8 = (
        out_swa_mxfp8
        if out_swa_mxfp8 is not None
        else torch.empty((rows, 528), dtype=torch.uint8, device=device)
    )
    fuse_kv_rope = angles is not None
    angles_arg = angles.contiguous() if fuse_kv_rope else projected_c[:1, :1]
    cos_stride = int(cos.stride(0)) if cos is not None else 0
    sin_stride = int(sin.stride(0)) if sin is not None else 0

    torch.library.wrap_triton(mla_norm_mxfp8_kernel)[(rows, 2, 1)](
        projected_c,
        qw,
        kw,
        query_low,
        kv_bf16,
        values_base,
        scale_rows_base,
        scale_mma_base,
        Q_FEATURES=int(q_features),
        KV_FEATURES=int(kv_features),
        EPSILON=float(eps),
        MIN_AMAX=float(min_amax),
        INCOMING_PDL=False,
        RELEASE_DEPENDENTS=False,
        ANGLES=angles_arg,
        FUSE_KV_ROPE=bool(fuse_kv_rope),
        SPLIT_ANGLES=bool(split_angles),
        WRITE_QBF=bool(write_qbf),
        WRITE_SCALE_ROWS=bool(write_scale_rows),
        COS=cos,
        SIN=sin,
        COS_STRIDE=cos_stride,
        SIN_STRIDE=sin_stride,
        KV_ROPE_DIM=int(kv_rope_dim),
        KV_SWA_OUT=swa_mxfp8_u8,
        QUANTIZE_SWA_KV=True,
        WRITE_KV_BF16=bool(write_kv_bf16),
        num_warps=8,
        enable_fp_fusion=False,
    )
    encoded_bases = (values_base, scale_rows_base, scale_mma_base)
    if write_kv_bf16:
        return query_low, kv_bf16, swa_mxfp8_u8, encoded_bases
    return query_low, swa_mxfp8_u8, encoded_bases
