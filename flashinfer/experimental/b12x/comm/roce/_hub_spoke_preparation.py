"""Preparation adapter for caller-owned ABI-16 hub-and-spoke RoCE transports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import ProgramKey, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall

from ._hub_spoke_tuning import (
    HUB_SPOKE_TUNING,
    RoceHubSpokeConfig,
    RoceHubSpokeQuery,
)

HUB_SPOKE_ABI_VERSION = 16


def _resolve_dtype(name: object) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    if isinstance(name, str) and hasattr(torch, name):
        dtype = getattr(torch, name)
        if isinstance(dtype, torch.dtype):
            return dtype
    raise ValueError(f"unsupported hub-and-spoke dtype {name!r}")


def _compile_config_dict(config: RoceHubSpokeConfig) -> dict[str, object]:
    """Return compile-binding parameters only so runtime knobs preserve compile keys."""
    return {
        "backend": config.backend,
        "copy_threads": config.copy_threads,
        "transfer_path": config.transfer_path,
        "wire_dtype": config.wire_dtype,
    }


@dataclass(frozen=True)
class _HubSpokeProgramCarrier:
    """Carrier advertising compile-binding ProgramKeys without external CUDA binaries."""

    programs: tuple[ProgramKey, ...]

    @property
    def __b12x_programs__(self) -> tuple[ProgramKey, ...]:
        return self.programs

    @property
    def __b12x_dependencies__(self) -> tuple[object, ...]:
        return ()


@program_cache(scope="preparation")
def compile_hub_spoke(payload, ordinal: int, compile_config: dict):
    """Compile real CuTe launchers when CUDA is available; otherwise emit a ProgramKey carrier."""
    query = RoceHubSpokeQuery(**dict(payload))
    wire_dtype = str(compile_config.get("wire_dtype", "bf16"))
    copy_threads = int(compile_config["copy_threads"])
    key_material = {
        "surface": query.surface,
        "world_size": query.world_size,
        "rank": query.rank,
        "hca_count": query.hca_count,
        "dtype": str(query.call.get("dtype", "bfloat16")),
        "ordinal": int(ordinal),
        "backend": str(compile_config["backend"]),
        "copy_threads": copy_threads,
        "transfer_path": str(compile_config["transfer_path"]),
        "wire_dtype": wire_dtype,
    }
    if torch.cuda.is_available() and bool(query.setup.get("compile_cute", True)):
        from ._hub_spoke_cute import get_hub_spoke_launchers

        with torch.cuda.device(ordinal):
            launchers = get_hub_spoke_launchers(
                query.world_size,
                query.rank,
                query.hca_count,
                copy_threads,
                wire_dtype,
                int(ordinal),
            )
        return {query.surface: launchers}
    digest = hashlib.sha256(
        json.dumps(key_material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    return {
        query.surface: _HubSpokeProgramCarrier(
            (ProgramKey("roce_hub_spoke", digest, name=query.surface),)
        )
    }


@dataclass(frozen=True)
class _PreparedHubSpoke:
    runtime: object
    programs: dict[str, object]
    selected_config: RoceHubSpokeConfig
    surface: str

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def dispatch(self, inp: torch.Tensor, *, out: torch.Tensor | None = None):
        return self.runtime.dispatch(inp, out=out, config=self.selected_config)

    def combine(self, inp: torch.Tensor, *, out: torch.Tensor | None = None):
        return self.runtime.combine(inp, out=out, config=self.selected_config)


def _check_runtime_compatibility(query: RoceHubSpokeQuery, runtime: object) -> None:
    abi_version = getattr(runtime, "abi_version", None)
    if abi_version is None:
        abi_version = getattr(runtime, "proxy_abi_version", None)
    if abi_version != HUB_SPOKE_ABI_VERSION:
        raise ValueError(
            f"hub-and-spoke RoCE requires ABI-{HUB_SPOKE_ABI_VERSION} transport; "
            f"got ABI {abi_version!r}"
        )
    if getattr(runtime, "topology", None) != "hub_spoke":
        raise ValueError(
            f"hub-and-spoke RoCE requires runtime.topology='hub_spoke'; "
            f"got {getattr(runtime, 'topology', None)!r}"
        )
    if (
        getattr(runtime, "world_size", None) != query.world_size
        or getattr(runtime, "rank", None) != query.rank
        or getattr(runtime, "hca_count", None) != query.hca_count
    ):
        raise ValueError("hub-and-spoke RoCE query differs from established runtime")
    for op_name in ("dispatch", "combine"):
        if not callable(getattr(runtime, op_name, None)):
            raise TypeError(
                f"hub-and-spoke ABI-{HUB_SPOKE_ABI_VERSION} runtime must define {op_name}()"
            )


def _hub_spoke_benchmark_call(query: RoceHubSpokeQuery):
    dtype = _resolve_dtype(query.call.get("dtype", "bfloat16"))
    elem_size = dtype.itemsize
    if query.payload_bytes % elem_size != 0:
        raise ValueError(
            f"payload_bytes ({query.payload_bytes}) is not divisible by {dtype} itemsize ({elem_size})"
        )
    numel = query.payload_bytes // elem_size
    is_dispatch = query.surface == "HubSpokeTransport.dispatch"

    def _build(state: object) -> PreparedCall:
        if not isinstance(state, _PreparedHubSpoke):
            raise TypeError("hub-and-spoke benchmark requires materialized state")
        device = state.runtime.device
        inp = torch.empty((numel,), dtype=dtype, device=device)
        out = torch.empty_like(inp)
        expected_fn = getattr(state.runtime, "expected_benchmark_output", None)
        fill_value = float(query.rank + 1)

        def _produce() -> None:
            inp.fill_(fill_value)

        def _reset() -> None:
            out.zero_()

        def _run():
            if is_dispatch:
                return state.dispatch(inp, out=out)
            return state.combine(inp, out=out)

        def _validate() -> None:
            if out.shape != inp.shape or out.dtype != inp.dtype:
                raise AssertionError(
                    f"hub-and-spoke output mismatch: got {tuple(out.shape)} {out.dtype}, "
                    f"expected {tuple(inp.shape)} {inp.dtype}"
                )
            if out.is_floating_point() and not bool(torch.isfinite(out).all()):
                raise AssertionError("hub-and-spoke benchmark output contains non-finite values")
            if callable(expected_fn):
                expected = expected_fn(query.surface, query, inp)
                if not torch.allclose(out.float(), expected.float(), rtol=1e-2, atol=1e-2):
                    raise AssertionError("hub-and-spoke benchmark output differs from expected values")
            elif bool((out == 0).all()):
                raise AssertionError("hub-and-spoke benchmark output remained zero after execution")

        return PreparedCall(
            run=_run,
            output=out,
            produce=_produce,
            reset=_reset,
            validate=_validate,
        )

    return _build


def prepared_hub_spoke_call(
    state: object, *, inp: torch.Tensor, out: torch.Tensor | None = None
) -> PreparedCall:
    """Prime a caller-owned ABI-16 hub-and-spoke dispatch or combine before publication."""
    if not isinstance(state, _PreparedHubSpoke):
        raise TypeError("hub-and-spoke callback requires materialized runtime state")
    if out is None:
        out = torch.empty_like(inp)
    if state.surface == "HubSpokeTransport.dispatch":
        return PreparedCall(run=lambda: state.dispatch(inp, out=out), output=out)
    return PreparedCall(run=lambda: state.combine(inp, out=out), output=out)


def plan_hub_spoke(
    query: RoceHubSpokeQuery,
    *,
    runtime: object,
    invocation: FrozenMapping = FrozenMapping(),
    override=None,
) -> Plan:
    """Build a tunable preparation plan for a caller-owned ABI-16 hub-and-spoke transport."""
    if not isinstance(query, RoceHubSpokeQuery):
        raise TypeError("plan_hub_spoke requires RoceHubSpokeQuery")
    HUB_SPOKE_TUNING.validate_query(query, None)
    _check_runtime_compatibility(query, runtime)
    if invocation:
        raise ValueError("hub-and-spoke RoCE invocation belongs in query")
    payload = HUB_SPOKE_TUNING.encode_query(query)

    def jobs(config, _device):
        cfg = (
            config
            if isinstance(config, RoceHubSpokeConfig)
            else HUB_SPOKE_TUNING.default_config(query, _device)
        )
        return (
            CompileJob.create(
                "b12x.comm.roce._hub_spoke_preparation:compile_hub_spoke",
                payload,
                CompileJob.DEVICE_ORDINAL,
                _compile_config_dict(cfg),
            ),
        )

    def materialize(selection, device):
        selected_cfg = (
            selection.config
            if selection is not None and isinstance(selection.config, RoceHubSpokeConfig)
            else HUB_SPOKE_TUNING.default_config(query, device)
        )
        programs = compile_hub_spoke(
            payload, device.ordinal, _compile_config_dict(selected_cfg)
        )
        load_programs(programs)
        prepare_hook = getattr(runtime, "prepare_hub_spoke", None)
        if callable(prepare_hook):
            prepare_hook(selected_cfg)
        return _PreparedHubSpoke(
            runtime=runtime,
            programs=programs,
            selected_config=selected_cfg,
            surface=query.surface,
        )

    return Plan(
        contract=HUB_SPOKE_TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
        _benchmark_call=_hub_spoke_benchmark_call(query),
        _device=runtime.device,
    )


__all__ = [
    "HUB_SPOKE_ABI_VERSION",
    "compile_hub_spoke",
    "plan_hub_spoke",
    "prepared_hub_spoke_call",
]
