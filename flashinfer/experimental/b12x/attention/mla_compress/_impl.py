"""Prepared-only binding for native CSA1/CSA2 compression."""

from __future__ import annotations
from dataclasses import dataclass
import torch
from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence.ple_hash._contracts import _require_mutation_alias_contract

SUPPORTS_STRIDED_VG = True


def supports_strided_vg() -> bool:
    """Return True when ``mla_compress`` accepts 2D row-strided ``values`` and ``gates`` views."""
    return SUPPORTS_STRIDED_VG


try:
    from ._cute import (
        _CompiledCompressPair,
        _compile_compress_no_commit,
    )
except ImportError:  # pragma: no cover - CPU-only environments without cutlass DSL
    _HAS_CUTE_NO_COMMIT = False

    class _CompiledCompressPair:  # type: ignore[no-redef]
        pass
else:
    _HAS_CUTE_NO_COMMIT = True


def _device(device):
    result = torch.device(device)
    return (
        torch.device("cuda", torch.cuda.current_device())
        if result.type == "cuda" and result.index is None
        else result
    )


@dataclass(frozen=True, kw_only=True)
class Caps:
    device: torch.device | str
    max_tokens: int
    max_requests: int
    max_states: int
    ratio: int
    head_dim: int = 512

    def __post_init__(self):
        object.__setattr__(self, "device", _device(self.device))
        if self.device.type != "cuda":
            raise ValueError("MLA compression requires CUDA")
        if self.ratio not in (1, 2) or self.head_dim != 512:
            raise ValueError("CSA compression supports ratio 1/2 and head_dim 512")
        if min(self.max_tokens, self.max_requests, self.max_states) <= 0:
            raise ValueError("compression capacities must be positive")
        if (
            max(self.max_tokens, self.max_requests) >= 2**31
            or self.max_states > (2**63 - 1) // 512
        ):
            raise ValueError("compression capacity exceeds native index range")


@dataclass(frozen=True)
class _State:
    caps: Caps
    compiled: object

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    def __post_init__(self):
        if isinstance(self.compiled, _CompiledCompressPair):
            from b12x._lib.compile_plan import (
                compile_only_launches_enabled,
                planning,
            )

            if not planning() and not compile_only_launches_enabled():
                self.compiled.resolve()

    def bind(self, **kwargs) -> "Binding":
        """Private binding hook used before a state is published."""
        return _bind_state(self, **kwargs)

    def run(self, binding: "Binding", *, skip_commit: bool = False):
        """Private launch hook used by mandatory preparation callbacks."""
        if binding._state is not self:
            raise ValueError("MLA compression binding belongs to another state")
        if skip_commit and self.caps.ratio != 2:
            raise ValueError(
                f"MLA compression skip_commit requires ratio=2, got ratio={self.caps.ratio}"
            )
        use_skip_commit = bool(skip_commit) and self.caps.ratio == 2
        if isinstance(self.compiled, _CompiledCompressPair):
            from cutlass import Int32
            from b12x._lib.compiler import run_compiled
            from b12x._lib.utils.device import current_cuda_stream

            target = self.compiled.no_commit if use_skip_commit else self.compiled.full
            with torch.cuda.device(self.caps.device):
                run_compiled(
                    target,
                    (
                        *binding._pointers,
                        Int32(binding.val_row_stride),
                        Int32(binding.gate_row_stride),
                        current_cuda_stream(),
                    ),
                )
        elif use_skip_commit:
            if not _HAS_CUTE_NO_COMMIT:
                raise RuntimeError("MLA compression skip_commit requires CuTe DSL")
            from cutlass import Int32
            from b12x._lib.compiler import run_compiled
            from b12x._lib.utils.device import current_cuda_stream

            c = self.caps
            compiled_nc = _compile_compress_no_commit(
                c.ratio, c.max_tokens, c.max_requests, c.max_states, c.device.index
            )
            with torch.cuda.device(c.device):
                run_compiled(
                    compiled_nc,
                    (
                        *binding._pointers,
                        Int32(binding.val_row_stride),
                        Int32(binding.gate_row_stride),
                        current_cuda_stream(),
                    ),
                )
        else:
            from ._cute import launch

            launch(binding)
        return binding.out, binding.emitted, binding.emitted_slots


@dataclass(frozen=True)
class Binding:
    _state: _State
    values: torch.Tensor
    gates: torch.Tensor | None
    weight: torch.Tensor
    query_start_loc: torch.Tensor
    positions: torch.Tensor
    state_ids: torch.Tensor
    destination_slots: torch.Tensor
    live_counts: torch.Tensor
    pending_values: torch.Tensor | None
    pending_gates: torch.Tensor | None
    pending_position: torch.Tensor | None
    out: torch.Tensor
    emitted: torch.Tensor
    emitted_slots: torch.Tensor
    _pointers: tuple
    plan: Plan | None
    val_row_stride: int = 512
    gate_row_stride: int = 512


def _need(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"invalid {name} tensor contract")


def _need_2d_row_strided(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    rows, cols = shape
    if (
        tuple(tensor.shape) != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or tensor.ndim != 2
        or int(tensor.stride(1)) != 1
        or int(tensor.stride(0)) < 0
        or (rows > 1 and int(tensor.stride(0)) < cols)
        or int(tensor.stride(0)) >= 2**31
    ):
        raise ValueError(f"invalid {name} tensor contract")


def _bind_state(
    state: _State,
    *,
    values,
    gates=None,
    weight,
    query_start_loc,
    positions,
    state_ids,
    destination_slots,
    live_counts,
    out,
    emitted,
    emitted_slots,
    pending_values=None,
    pending_gates=None,
    pending_position=None,
    plan: Plan | None = None,
):
    c = state.caps
    _need_2d_row_strided(
        "values",
        values,
        (c.max_tokens, 512),
        torch.float32 if c.ratio == 2 else torch.bfloat16,
        c.device,
    )
    _need("weight", weight, (512,), torch.float32, c.device)
    _need(
        "query_start_loc", query_start_loc, (c.max_requests + 1,), torch.int32, c.device
    )
    _need("positions", positions, (c.max_requests,), torch.int64, c.device)
    _need("state_ids", state_ids, (c.max_requests,), torch.int64, c.device)
    _need(
        "destination_slots", destination_slots, (c.max_tokens,), torch.int64, c.device
    )
    _need("live_counts", live_counts, (2,), torch.int32, c.device)
    _need("out", out, (c.max_tokens, 512), torch.bfloat16, c.device)
    _need("emitted", emitted, (c.max_tokens,), torch.bool, c.device)
    _need("emitted_slots", emitted_slots, (c.max_tokens,), torch.int64, c.device)
    if c.ratio == 2:
        _need_2d_row_strided(
            "gates", gates, (c.max_tokens, 512), torch.float32, c.device
        )
        _need(
            "pending_values",
            pending_values,
            (c.max_states, 512),
            torch.float32,
            c.device,
        )
        _need(
            "pending_gates", pending_gates, (c.max_states, 512), torch.float32, c.device
        )
        _need(
            "pending_position", pending_position, (c.max_states,), torch.int64, c.device
        )
    else:
        if any(
            value is not None
            for value in (gates, pending_values, pending_gates, pending_position)
        ):
            raise ValueError("ratio 1 does not consume gates or pending state")
        gates = pending_values = pending_gates = pending_position = None
    mutable = (("out", out), ("emitted", emitted), ("emitted_slots", emitted_slots))
    if c.ratio == 2:
        mutable += (
            ("pending_values", pending_values),
            ("pending_gates", pending_gates),
            ("pending_position", pending_position),
        )
    _require_mutation_alias_contract(
        mutable=mutable,
        read_only=(
            ("values", values),
            ("gates", gates if gates is not None else values),
            ("weight", weight),
            ("query_start_loc", query_start_loc),
            ("positions", positions),
            ("state_ids", state_ids),
            ("destination_slots", destination_slots),
            ("live_counts", live_counts),
        ),
    )
    from ._cute import pointers

    tensors = (
        values,
        gates if gates is not None else values,
        weight,
        query_start_loc,
        positions,
        state_ids,
        destination_slots,
        live_counts,
        pending_values if pending_values is not None else values,
        pending_gates if pending_gates is not None else values,
        pending_position if pending_position is not None else state_ids,
        out,
        emitted,
        emitted_slots,
    )
    val_row_stride = int(values.stride(0)) if c.max_tokens > 1 else 512
    gate_row_stride = (
        int(gates.stride(0))
        if (gates is not None and c.max_tokens > 1)
        else val_row_stride
    )
    return Binding(
        state,
        values,
        gates,
        weight,
        query_start_loc,
        positions,
        state_ids,
        destination_slots,
        live_counts,
        pending_values,
        pending_gates,
        pending_position,
        out,
        emitted,
        emitted_slots,
        pointers(tensors),
        plan,
        val_row_stride,
        gate_row_stride,
    )


def bind(plan: Plan, **kwargs):
    state = require_prepared(plan, "attention.mla_compress")
    if not isinstance(state, _State):
        raise TypeError("plan does not own MLA compression")
    return state.bind(plan=plan, **kwargs)


@torch.library.custom_op(
    "b12x::mla_compress_ratio1",
    mutates_args=("out", "emitted", "emitted_slots"),
)
def _run_ratio1(
    plan_handle: int,
    values: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
) -> None:
    binding = bind(
        plan_from_handle(plan_handle),
        values=values,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
    )
    binding._state.run(binding)


@torch.library.register_fake("b12x::mla_compress_ratio1")
def _run_ratio1_fake(
    plan_handle: int,
    values: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::mla_compress_ratio2",
    mutates_args=(
        "out",
        "emitted",
        "emitted_slots",
        "pending_values",
        "pending_gates",
        "pending_position",
    ),
)
def _run_ratio2(
    plan_handle: int,
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    pending_values: torch.Tensor,
    pending_gates: torch.Tensor,
    pending_position: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
    skip_commit: bool = False,
) -> None:
    binding = bind(
        plan_from_handle(plan_handle),
        values=values,
        gates=gates,
        weight=weight,
        query_start_loc=query_start_loc,
        positions=positions,
        state_ids=state_ids,
        destination_slots=destination_slots,
        live_counts=live_counts,
        pending_values=pending_values,
        pending_gates=pending_gates,
        pending_position=pending_position,
        out=out,
        emitted=emitted,
        emitted_slots=emitted_slots,
    )
    binding._state.run(binding, skip_commit=skip_commit)


@torch.library.register_fake("b12x::mla_compress_ratio2")
def _run_ratio2_fake(
    plan_handle: int,
    values: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    state_ids: torch.Tensor,
    destination_slots: torch.Tensor,
    live_counts: torch.Tensor,
    pending_values: torch.Tensor,
    pending_gates: torch.Tensor,
    pending_position: torch.Tensor,
    out: torch.Tensor,
    emitted: torch.Tensor,
    emitted_slots: torch.Tensor,
    skip_commit: bool = False,
) -> None:
    return None


def run(binding: Binding, *, skip_commit: bool = False):
    if not isinstance(binding, Binding):
        raise TypeError("run requires an MLA compression Binding")
    plan = binding.plan
    if plan is None:
        raise TypeError("public MLA compression run requires a prepared Plan")
    # Validate the plan inside the opaque operator; its private members must
    # never be inspected by Dynamo while tracing this Python facade.
    if binding.gates is None:
        if skip_commit:
            raise ValueError("MLA compression skip_commit requires ratio=2")
        _run_ratio1(
            plan.handle,
            binding.values,
            binding.weight,
            binding.query_start_loc,
            binding.positions,
            binding.state_ids,
            binding.destination_slots,
            binding.live_counts,
            binding.out,
            binding.emitted,
            binding.emitted_slots,
        )
    else:
        if (
            binding.gates is None
            or binding.pending_values is None
            or binding.pending_gates is None
            or binding.pending_position is None
        ):
            raise ValueError(
                "ratio 2 MLA compression binding requires gate and pending-state tensors"
            )
        _run_ratio2(
            plan.handle,
            binding.values,
            binding.gates,
            binding.weight,
            binding.query_start_loc,
            binding.positions,
            binding.state_ids,
            binding.destination_slots,
            binding.live_counts,
            binding.pending_values,
            binding.pending_gates,
            binding.pending_position,
            binding.out,
            binding.emitted,
            binding.emitted_slots,
            skip_commit=bool(skip_commit),
        )
    return binding.out, binding.emitted, binding.emitted_slots
