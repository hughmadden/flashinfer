"""Numerical and launch contract for split normalization and query encoding."""

from dataclasses import asdict, dataclass, fields
from b12x.preparation import Knob, ParameterBinding, TuningContract


@dataclass(frozen=True, kw_only=True)
class Query:
    rows: int
    query_weight_dtype: str
    kv_weight_dtype: str
    query_features: int = 1280
    kv_features: int = 512
    epsilon: float = 1e-20
    min_amax: float = 1e-4
    # Affine weights are ready before the projected-input producer launches.
    affine_prefetch_ready: bool = False
    # A dependent GEMM may start early but waits before reading encoded rows.
    release_dependents: bool = False
    # Fuse rotary embeddings on the last 64 KV features (BF16 seam preserved).
    fuse_kv_rope: bool = False
    split_angles: bool = False
    write_qbf: bool = True
    write_scale_rows: bool = True
    # Optional trailing KV rotary dimension (0 disables KV RoPE; 64 fuses it via cos/sin).
    kv_rope_dim: int = 0
    # Optional block-32 SWA MXFP8 quantization (528 B/row: 512 FP8 + 16 UE8M0 scales).
    quantize_swa_kv: bool = False
    write_kv_bf16: bool = True


@dataclass(frozen=True)
class Config:
    programmatic_serialization: bool = False


def validate_query(query, device):
    if not isinstance(query, Query):
        raise TypeError("MLA normalization requires Query")
    if type(query.affine_prefetch_ready) is not bool:
        raise TypeError("affine prefetch readiness must be boolean")
    if type(query.release_dependents) is not bool:
        raise TypeError("dependent launch release must be boolean")
    if type(query.fuse_kv_rope) is not bool:
        raise TypeError("fused KV RoPE setting must be boolean")
    if type(query.split_angles) is not bool:
        raise TypeError("split rotary angles setting must be boolean")
    if type(query.write_qbf) is not bool:
        raise TypeError("write_qbf setting must be boolean")
    if type(query.write_scale_rows) is not bool:
        raise TypeError("write_scale_rows setting must be boolean")
    if type(query.quantize_swa_kv) is not bool:
        raise TypeError("quantize_swa_kv setting must be boolean")
    if type(query.write_kv_bf16) is not bool:
        raise TypeError("write_kv_bf16 setting must be boolean")
    if query.split_angles and not query.fuse_kv_rope:
        raise ValueError("split rotary angles require fused KV RoPE")
    if type(query.kv_rope_dim) is not int or query.kv_rope_dim not in (0, 64):
        raise ValueError("kv_rope_dim must be 0 or 64")
    if query.fuse_kv_rope and query.kv_rope_dim > 0:
        raise ValueError("fuse_kv_rope and kv_rope_dim are mutually exclusive")
    if not query.write_kv_bf16 and not query.quantize_swa_kv:
        raise ValueError("MLA normalization must write BF16 KV or SWA MXFP8 KV")
    if (
        type(query.rows) is not int
        or not 0 < query.rows <= 2**31 - 1
        or query.query_weight_dtype not in ("bfloat16", "float32")
        or query.kv_weight_dtype not in ("bfloat16", "float32")
        or (query.query_features, query.kv_features) != (1280, 512)
        or query.epsilon != 1e-20
        or query.min_amax != 1e-4
    ):
        raise ValueError(
            "split normalization requires BF16 rows, 1280+512 features, epsilon=1e-20 and min_amax=1e-4"
        )


def validate_config(query, config, device):
    if (
        not isinstance(config, Config)
        or type(config.programmatic_serialization) is not bool
    ):
        raise TypeError(
            "MLA normalization launch requires a boolean programmatic-serialization setting"
        )
    if config.programmatic_serialization and not query.affine_prefetch_ready:
        raise ValueError("programmatic affine prefetch requires declared readiness")
    if (
        config.programmatic_serialization
        and device is not None
        and device.compute_capability[0] < 9
    ):
        raise ValueError("programmatic serialization requires SM90 or newer")


TUNING = TuningContract(
    component_id="quantization.mla_norm_mxfp8",
    query_schema_version=5,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(Query)),
    config_fields=frozenset({"programmatic_serialization"}),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda p: Config(**dict(p)),
    validate_query=validate_query,
    validate_config=validate_config,
    default_config=lambda q, d: Config(),
    candidate_contract_version=1,
    knobs=(
        Knob(
            name="programmatic_serialization",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=lambda q, d: {
        "programmatic_serialization": (
            (False, True)
            if (q.affine_prefetch_ready and (d is None or d.compute_capability[0] >= 9))
            else (False,)
        )
    },
)
