# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Query, configuration, and tuning contract for :mod:`b12x.moe.persistent`."""

from __future__ import annotations

from dataclasses import dataclass, replace

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    TuningContract,
)

PERSISTENT_KINDS: tuple[str, ...] = (
    "w4a8_ffn",
    "w4a8_layer",
    "trellismx_pre_ffn",
    "trellismx_post_ffn",
)
_LAYER_HIDDEN = 5120
_SUPPORTED_MAX_ROWS = (8, 16, 96)
_SUPPORTED_MODES = ("full_tail", "ffn_only")
_SUPPORTED_SCORE_FUNCS = ("sqrtsoftplus", "sigmoid")
_SUPPORTED_WORLD_SIZES = (1, 2, 3, 4)
_W4A8_SUPPORTED_INTERS = (576, 768, 1152)
_TRELLISMX_SUPPORTED_INTERS = (576, 768, 1152, 2304)
_SUPPORTED_OA = (2048, 3072, 4096, 8192)
_SUPPORTED_P8_INPUT_MODES = ("1plane", "rp2")
_W4A8_SUPPORTED_EXPERTS_TOPK = ((384, 6), (128, 3))
_DEFAULT_TWO_SHOT_W0_MIN = 16
_DEFAULT_TWO_SHOT_W1_MIN = 129


def _static_router_min_grid(num_experts: int) -> int:
    """Minimum grid CTA count for the disjoint static router/Phase-0 partition."""
    return 160 if int(num_experts) == 384 else 120


def min_grid_ctas(query: PersistentQuery) -> int:
    """Return the minimum grid CTA count required by the persistent megakernel."""
    if query.kind == "trellismx_post_ffn":
        return 0
    if query.kind == "w4a8_ffn":
        return 1
    base_min = _static_router_min_grid(query.num_experts)
    if query.kind == "trellismx_pre_ffn":
        tg_size = 8 if query.max_rows == 8 else 16
        max_tgs = (query.max_rows + tg_size - 1) // tg_size
        gate_n_blocks = query.num_experts // 64
        gate_kp = 20 if max_tgs == 1 else 10
        gate_tasks_per_tg = gate_n_blocks * gate_kp
        max_mix_tiles = (query.max_rows + 7) // 8 if query.mode == "full_tail" else 0
        return max(base_min, gate_tasks_per_tg + max_mix_tiles, max_mix_tiles + 1)
    return base_min


def _default_oa(kind: str, intermediate: int) -> int:
    inter = int(intermediate)
    if inter == 2304:
        if kind in ("trellismx_pre_ffn", "trellismx_post_ffn"):
            return 8192
    elif inter == 1152:
        return 4096
    elif inter == 768:
        return 3072
    elif inter == 576:
        return 2048
    supported = (
        _TRELLISMX_SUPPORTED_INTERS
        if kind in ("trellismx_pre_ffn", "trellismx_post_ffn")
        else _W4A8_SUPPORTED_INTERS
    )
    raise ValueError(
        f"intermediate must be in {supported} for kind={kind!r}, got {intermediate}"
    )


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True, kw_only=True)
class PersistentQuery:
    """Rank-invariant compile and launch specification for one persistent megakernel."""

    kind: str
    num_experts: int
    top_k: int
    hidden: int = _LAYER_HIDDEN
    intermediate: int = 576
    max_rows: int = 8
    mode: str = "ffn_only"
    oa: int | None = None
    use_pdl: bool = True
    score_func: str = "sqrtsoftplus"
    csf_inline: bool = False
    world_size: int = 1
    fuse_post_mhc: bool = False
    p8_input_mode: str = "1plane"
    fp16_route_output: bool = False
    has_shared_out: bool = True
    two_shot_w0_min: int = _DEFAULT_TWO_SHOT_W0_MIN
    two_shot_w1_min: int = _DEFAULT_TWO_SHOT_W1_MIN
    inbox_max_rows: int | None = None


@dataclass(frozen=True, kw_only=True)
class PersistentConfig:
    """Prepared execution configuration for one persistent megakernel."""

    backend: str = "cutedsl"
    ctas_per_sm: int = 2

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> PersistentConfig:
        expected = {"backend", "ctas_per_sm"}
        if set(payload) != expected:
            raise ValueError(f"persistent config fields must be {expected}")
        return cls(
            backend=str(payload["backend"]),
            ctas_per_sm=_check_int("ctas_per_sm", payload["ctas_per_sm"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "ctas_per_sm": self.ctas_per_sm,
        }


def normalize_query(query: PersistentQuery) -> PersistentQuery:
    """Validate and normalize optional fields on ``query`` into a canonical query."""
    if not isinstance(query, PersistentQuery):
        raise TypeError("query must be PersistentQuery")
    if query.kind not in PERSISTENT_KINDS:
        raise ValueError(f"kind must be in {PERSISTENT_KINDS}, got {query.kind!r}")
    num_experts = _check_int("num_experts", query.num_experts)
    top_k = _check_int("top_k", query.top_k)
    hidden = _check_int("hidden", query.hidden)
    intermediate = _check_int("intermediate", query.intermediate)
    max_rows = _check_int("max_rows", query.max_rows)
    world_size = _check_int("world_size", query.world_size)
    two_shot_w0_min = _check_int("two_shot_w0_min", query.two_shot_w0_min)
    two_shot_w1_min = _check_int("two_shot_w1_min", query.two_shot_w1_min)
    use_pdl = _check_bool("use_pdl", query.use_pdl)
    csf_inline = _check_bool("csf_inline", query.csf_inline)
    fuse_post_mhc = _check_bool("fuse_post_mhc", query.fuse_post_mhc)
    fp16_route_output = _check_bool("fp16_route_output", query.fp16_route_output)
    has_shared_out = _check_bool("has_shared_out", query.has_shared_out)

    if hidden != _LAYER_HIDDEN:
        raise ValueError(f"hidden must be {_LAYER_HIDDEN}, got {hidden}")
    if max_rows not in _SUPPORTED_MAX_ROWS:
        raise ValueError(f"max_rows must be in {_SUPPORTED_MAX_ROWS}, got {max_rows}")
    if world_size not in _SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"world_size must be in {_SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    inbox_max_rows = (
        max_rows
        if query.inbox_max_rows is None
        else _check_int("inbox_max_rows", query.inbox_max_rows)
    )
    if inbox_max_rows < max_rows:
        raise ValueError(
            f"inbox_max_rows ({inbox_max_rows}) must be >= max_rows ({max_rows})"
        )

    if query.kind in ("w4a8_ffn", "w4a8_layer"):
        if (num_experts, top_k) not in _W4A8_SUPPORTED_EXPERTS_TOPK:
            raise ValueError(
                f"{query.kind} supports (num_experts, top_k) in "
                f"{_W4A8_SUPPORTED_EXPERTS_TOPK}, got ({num_experts}, {top_k})"
            )
        if intermediate not in _W4A8_SUPPORTED_INTERS:
            raise ValueError(
                f"intermediate must be in {_W4A8_SUPPORTED_INTERS}, got {intermediate}"
            )
        if query.score_func not in _SUPPORTED_SCORE_FUNCS:
            raise ValueError(
                f"score_func must be in {_SUPPORTED_SCORE_FUNCS}, got {query.score_func!r}"
            )
        if query.kind == "w4a8_ffn":
            mode = "ffn_only"
            if query.mode != "ffn_only":
                raise ValueError(
                    f"w4a8_ffn requires mode='ffn_only', got {query.mode!r}"
                )
            if query.oa is not None:
                oa_check = _check_int("oa", query.oa)
                if oa_check not in _SUPPORTED_OA:
                    raise ValueError(f"oa must be in {_SUPPORTED_OA}, got {oa_check}")
            oa = _default_oa(query.kind, intermediate)
            two_shot_w0_min = _DEFAULT_TWO_SHOT_W0_MIN
        else:
            mode = str(query.mode)
            if mode not in _SUPPORTED_MODES:
                raise ValueError(f"mode must be in {_SUPPORTED_MODES}, got {mode!r}")
            oa = (
                _default_oa(query.kind, intermediate)
                if query.oa is None
                else _check_int("oa", query.oa)
            )
            if oa not in _SUPPORTED_OA:
                raise ValueError(f"oa must be in {_SUPPORTED_OA}, got {oa}")
        score_func = str(query.score_func)
        p8_input_mode = "1plane"
        fp16_route_output = False
        has_shared_out = True
    elif query.kind == "trellismx_pre_ffn":
        if (num_experts, top_k) not in _W4A8_SUPPORTED_EXPERTS_TOPK:
            raise ValueError(
                f"trellismx_pre_ffn supports (num_experts, top_k) in "
                f"{_W4A8_SUPPORTED_EXPERTS_TOPK}, got ({num_experts}, {top_k})"
            )
        if intermediate not in _TRELLISMX_SUPPORTED_INTERS:
            raise ValueError(
                f"intermediate must be in {_TRELLISMX_SUPPORTED_INTERS}, got {intermediate}"
            )
        mode = str(query.mode)
        if mode not in _SUPPORTED_MODES:
            raise ValueError(f"mode must be in {_SUPPORTED_MODES}, got {mode!r}")
        oa = (
            _default_oa(query.kind, intermediate)
            if query.oa is None
            else _check_int("oa", query.oa)
        )
        if oa not in _SUPPORTED_OA:
            raise ValueError(f"oa must be in {_SUPPORTED_OA}, got {oa}")
        if query.score_func not in _SUPPORTED_SCORE_FUNCS:
            raise ValueError(
                f"score_func must be in {_SUPPORTED_SCORE_FUNCS}, got {query.score_func!r}"
            )
        score_func = str(query.score_func)
        p8_input_mode = str(query.p8_input_mode)
        if p8_input_mode not in _SUPPORTED_P8_INPUT_MODES:
            raise ValueError(
                f"p8_input_mode must be in {_SUPPORTED_P8_INPUT_MODES}, got {p8_input_mode!r}"
            )
        if csf_inline:
            raise ValueError("trellismx_pre_ffn does not accept csf_inline=True")
        if fuse_post_mhc:
            raise ValueError("trellismx_pre_ffn does not accept fuse_post_mhc=True")
        fp16_route_output = False
        has_shared_out = True
        two_shot_w1_min = _DEFAULT_TWO_SHOT_W1_MIN
    else:  # trellismx_post_ffn
        if num_experts <= 0 or top_k <= 0:
            raise ValueError(
                f"trellismx_post_ffn requires positive num_experts and top_k, "
                f"got ({num_experts}, {top_k})"
            )
        if intermediate not in _TRELLISMX_SUPPORTED_INTERS:
            raise ValueError(
                f"intermediate must be in {_TRELLISMX_SUPPORTED_INTERS}, got {intermediate}"
            )
        mode = str(query.mode)
        if mode not in _SUPPORTED_MODES:
            raise ValueError(f"mode must be in {_SUPPORTED_MODES}, got {mode!r}")
        oa = (
            _default_oa(query.kind, intermediate)
            if query.oa is None
            else _check_int("oa", query.oa)
        )
        if oa not in _SUPPORTED_OA:
            raise ValueError(f"oa must be in {_SUPPORTED_OA}, got {oa}")
        if query.score_func not in _SUPPORTED_SCORE_FUNCS:
            raise ValueError(
                f"score_func must be in {_SUPPORTED_SCORE_FUNCS}, got {query.score_func!r}"
            )
        if csf_inline:
            raise ValueError("trellismx_post_ffn does not accept csf_inline=True")
        score_func = "sqrtsoftplus"
        p8_input_mode = "1plane"
        two_shot_w0_min = _DEFAULT_TWO_SHOT_W0_MIN
        two_shot_w1_min = _DEFAULT_TWO_SHOT_W1_MIN

    return replace(
        query,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        intermediate=intermediate,
        max_rows=max_rows,
        mode=mode,
        oa=oa,
        use_pdl=use_pdl,
        score_func=score_func,
        csf_inline=csf_inline,
        world_size=world_size,
        fuse_post_mhc=fuse_post_mhc,
        p8_input_mode=p8_input_mode,
        fp16_route_output=fp16_route_output,
        has_shared_out=has_shared_out,
        two_shot_w0_min=two_shot_w0_min,
        two_shot_w1_min=two_shot_w1_min,
        inbox_max_rows=inbox_max_rows,
    )


def validate_query(
    query: PersistentQuery, device: DeviceIdentity | None = None
) -> None:
    normalized = normalize_query(query)
    if device is not None:
        if device.sm_count <= 0:
            raise ValueError(f"device sm_count must be positive, got {device.sm_count}")
        required = min_grid_ctas(normalized)
        if device.sm_count * 2 < required:
            raise ValueError(
                f"device sm_count={device.sm_count} cannot satisfy minimum grid "
                f"{required} CTAs (max {device.sm_count * 2} at ctas_per_sm=2) "
                f"for kind={normalized.kind!r}, num_experts={normalized.num_experts}"
            )


def validate_config(
    query: PersistentQuery,
    config: PersistentConfig,
    device: DeviceIdentity | None = None,
) -> None:
    normalized = normalize_query(query)
    if not isinstance(config, PersistentConfig):
        raise TypeError("config must be PersistentConfig")
    if config.backend != "cutedsl":
        raise ValueError(f"unsupported persistent MoE backend {config.backend!r}")
    if config.ctas_per_sm not in (1, 2):
        raise ValueError(f"ctas_per_sm must be 1 or 2, got {config.ctas_per_sm}")
    if device is not None:
        if device.sm_count <= 0:
            raise ValueError(f"device sm_count must be positive, got {device.sm_count}")
        required = min_grid_ctas(normalized)
        grid_ctas = device.sm_count * config.ctas_per_sm
        if grid_ctas < required:
            raise ValueError(
                f"grid_ctas={grid_ctas} (sm_count={device.sm_count} * "
                f"ctas_per_sm={config.ctas_per_sm}) must be >= {required} "
                f"for kind={normalized.kind!r}, num_experts={normalized.num_experts}"
            )


def default_config(
    query: PersistentQuery, _device: DeviceIdentity | None = None
) -> PersistentConfig:
    del query
    return PersistentConfig(backend="cutedsl", ctas_per_sm=2)


def _encode_query(query: PersistentQuery) -> dict[str, object]:
    normalized = normalize_query(query)
    return {name: getattr(normalized, name) for name in normalized.__dataclass_fields__}


def _tuning_parameters(
    query: PersistentQuery, device: DeviceIdentity | None
) -> dict[str, tuple[object, ...]]:
    normalized = normalize_query(query)
    if normalized.kind == "w4a8_ffn":
        static_min = _static_router_min_grid(normalized.num_experts)
        if device is not None and device.sm_count < static_min:
            return {"ctas_per_sm": (2,)}
        return {"ctas_per_sm": (1, 2)}
    return {"ctas_per_sm": (2,)}


TUNING = TuningContract(
    component_id="moe.persistent",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(PersistentQuery.__dataclass_fields__),
    config_fields=frozenset(PersistentConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=PersistentConfig.to_dict,
    decode_config=PersistentConfig.from_config,
    validate_query=validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="backend", values=("cutedsl",), binding=ParameterBinding.COMPILE),
        Knob(name="ctas_per_sm", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=2,
    parameters=_tuning_parameters,
)

__all__ = [
    "PERSISTENT_KINDS",
    "PersistentConfig",
    "PersistentQuery",
    "TUNING",
    "default_config",
    "min_grid_ctas",
    "normalize_query",
    "validate_config",
    "validate_query",
]
