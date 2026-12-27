"""Prepared launch ownership for a caller-created RoCE runtime."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall

from ._hub_spoke_preparation import plan_hub_spoke
from ._hub_spoke_tuning import RoceHubSpokeQuery
from ._tuning import RoceConfig, RoceQuery, TUNING


def _scatter_gather_operations() -> tuple[str, ...]:
    from ._scatter_gather_cute import OPERATIONS

    return OPERATIONS


def _ring_scatter_gather_operations(*, include_rsag: bool = False) -> tuple[str, ...]:
    from ._ring_scatter_gather_cute import OPERATIONS

    if include_rsag:
        return OPERATIONS
    return tuple(op for op in OPERATIONS if op != "ring_rsag")


def _compile_config_dict(config: RoceConfig) -> dict[str, object]:
    """Return compile-binding fields only so runtime knobs preserve compile keys."""
    return {
        "backend": config.backend,
        "threads": config.threads,
        "algorithm": config.algorithm,
    }


def _dtypes(query: RoceQuery) -> tuple[torch.dtype, ...]:
    values = tuple(query.call.get("dtypes", ()))
    if not values:
        raise ValueError("RoCE declaration requires call.dtypes")
    return tuple(
        getattr(torch, value) if isinstance(value, str) else value for value in values
    )


@program_cache(scope="preparation")
def compile_roce(payload, ordinal: int, config: dict | None = None):
    """Resolve exactly the all-reduce/all-gather launchers in a declaration."""
    from . import (
        _allgather_cute,
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _twoshot_cute,
        _varlen_cute,
    )
    from ._oneshot_cute import get_launcher
    from .roce_oneshot import _DTYPE_NAMES

    query = RoceQuery(**dict(payload))
    setup = query.setup
    threads = int(setup["threads"]) if config is None else int(config["threads"])
    selected_algorithm = None if config is None else str(config.get("algorithm", "oneshot"))
    need_pipe = config is None or query.surface != "AllReduce.all_reduce" or selected_algorithm == "twoshot"
    common = (
        query.world_size,
        query.rank,
        threads,
        int(setup["slots"]),
        int(setup["flag_stride"]),
        int(setup["hca_count"]),
        ordinal,
    )
    with torch.cuda.device(ordinal):
        programs = {
            dtype: get_launcher(_DTYPE_NAMES[dtype], *common)
            for dtype in _dtypes(query)
        }
        if bool(setup.get("ring2", False)) and query.world_size == 4:
            for dtype in _dtypes(query):
                if dtype == torch.bfloat16:
                    programs[("ring2", dtype)] = _ring2_cute.get_launcher(
                        _DTYPE_NAMES[dtype], *common
                    )
        programs["gather"] = _allgather_cute.get_launcher(*common)
        max_chunks = int(setup.get("pipe_chunks", 0))
        if max_chunks and need_pipe:
            for dtype in _dtypes(query):
                programs[("twoshot", dtype)] = _twoshot_cute.get_launcher(
                    _DTYPE_NAMES[dtype],
                    query.world_size,
                    query.rank,
                    threads,
                    int(setup["flag_stride"]),
                    int(setup["hca_count"]),
                    max_chunks,
                    ordinal,
                )
                for operation in _scatter_gather_cute.OPERATIONS:
                    programs[(operation, dtype)] = _scatter_gather_cute.get_launcher(
                        operation,
                        _DTYPE_NAMES[dtype],
                        query.world_size,
                        query.rank,
                        threads,
                        int(setup["flag_stride"]),
                        int(setup["hca_count"]),
                        max_chunks,
                        ordinal,
                    )
                if bool(setup.get("ring_rs_ag", False)) and query.world_size >= 3:
                    for operation in _ring_scatter_gather_operations(
                        include_rsag=bool(setup.get("ring_rsag_allreduce", False))
                    ):
                        programs[(operation, dtype)] = (
                            _ring_scatter_gather_cute.get_launcher(
                                operation,
                                _DTYPE_NAMES[dtype],
                                query.world_size,
                                query.rank,
                                threads,
                                int(setup["flag_stride"]),
                                int(setup["hca_count"]),
                                max_chunks,
                                ordinal,
                            )
                        )
        varlen_chunks = int(setup.get("varlen_chunks", 0))
        if varlen_chunks:
            programs["varlen"] = _varlen_cute.get_launcher(
                query.world_size,
                query.rank,
                threads,
                int(setup["flag_stride"]),
                int(setup["hca_count"]),
                varlen_chunks,
                ordinal,
            )
        return programs


@dataclass(frozen=True)
class _PreparedRoce:
    runtime: object
    reduce_launchers: dict[torch.dtype, object]
    gather_launcher: object
    twoshot_launchers: dict[torch.dtype, object]
    varlen_launcher: object = None
    # (operation, dtype) -> launcher of the pipelined reduce-scatter and shard gather.
    scatter_gather_launchers: dict[tuple[str, torch.dtype], object] = field(
        default_factory=dict
    )
    # dtype -> launcher of the 4-rank closed-ring two-step split-buffer all-reduce.
    ring2_launchers: dict[torch.dtype, object] = field(default_factory=dict)
    ring_sg_launchers: dict[tuple[str, torch.dtype], object] = field(
        default_factory=dict
    )
    selected_config: RoceConfig | None = None

    @property
    def __b12x_dependencies__(self):
        return (
            self.reduce_launchers,
            self.gather_launcher,
            self.twoshot_launchers,
            self.varlen_launcher,
            self.scatter_gather_launchers,
            self.ring2_launchers,
            self.ring_sg_launchers,
        )

    @property
    def supports_gated_all_gather(self) -> bool:
        """True: direct all-gather supports device-side barrier-free gating."""
        return True

    @property
    def supports_ring_rs_addend(self) -> bool:
        """True when closed-ring 1-hop reduce-scatter fuses ``addend`` in-kernel."""
        return bool(getattr(self.runtime, "supports_ring_rs_addend", False))

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        addend: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_all_reduce(
            inp, prepared=self, out=out, addend=addend
        )

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        addend: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_reduce_scatter(
            inp, prepared=self, out=out, addend=addend
        )

    def gather_shards(self, inp: torch.Tensor, *, out: torch.Tensor | None = None):
        return self.runtime._run_prepared_gather_shards(inp, prepared=self, out=out)

    def all_gather(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_all_gather(
            inp, prepared=self, dim=0, out=out, gate=gate
        )

    def all_gather_varlen(
        self,
        source: torch.Tensor,
        counts: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_all_gather_varlen(
            source, counts, prepared=self, out=out
        )


def prepared_call(
    state: object, *, inp: torch.Tensor, out: torch.Tensor | None = None
) -> PreparedCall:
    """Prime an actual caller-owned collective before publication.

    This deliberately uses the materialized state directly instead of
    resolving it through the plan early.  The session installs the plan's
    prepared state only after this invocation has successfully loaded and
    launched the native program.
    """
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    if out is None:
        out = torch.empty_like(inp)
    return PreparedCall(run=lambda: state.all_reduce(inp, out=out), output=out)


def prepared_gather_call(state: object, *, inp: torch.Tensor) -> PreparedCall:
    """Prime the actual RDMA all-gather launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(run=lambda: state.all_gather(inp))


def prepared_reduce_scatter_call(
    state: object,
    *,
    inp: torch.Tensor,
    out: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
) -> PreparedCall:
    """Prime the actual pipelined reduce-scatter launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(
        run=lambda: state.reduce_scatter(inp, out=out, addend=addend), output=out
    )


def prepared_gather_shards_call(
    state: object, *, inp: torch.Tensor, out: torch.Tensor | None = None
) -> PreparedCall:
    """Prime the actual pipelined shard-gather launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(run=lambda: state.gather_shards(inp, out=out), output=out)


def prepared_varlen_call(
    state: object,
    *,
    source: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor | None = None,
) -> PreparedCall:
    """Prime the actual variable-length all-gather launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(run=lambda: state.all_gather_varlen(source, counts, out=out))


def _roce_benchmark_call(query: RoceQuery):
    """Build a plan-owned representative collective benchmark when shape/size is declared."""
    raw_dtypes = _dtypes(query)
    dtype = raw_dtypes[0]
    raw_shape = query.call.get("shape")
    raw_bytes = query.call.get("payload_bytes")
    if raw_shape is not None:
        shape = tuple(int(dim) for dim in raw_shape)
    elif raw_bytes is not None:
        nbytes = int(raw_bytes)
        if nbytes <= 0 or nbytes % dtype.itemsize != 0:
            raise ValueError(
                f"RoCE benchmark payload_bytes ({nbytes}) must be a positive multiple of {dtype} itemsize ({dtype.itemsize})"
            )
        numel = nbytes // dtype.itemsize
        if query.surface == "AllReduce.reduce_scatter":
            if numel % query.world_size != 0:
                raise ValueError(
                    "RoCE reduce_scatter benchmark requires elements divisible by world_size"
                )
            shape = (query.world_size, numel // query.world_size)
        else:
            shape = (numel,)
    else:
        return None

    surface = query.surface
    rank = query.rank
    world_size = query.world_size

    def _build(state: object) -> PreparedCall:
        if not isinstance(state, _PreparedRoce):
            raise TypeError("RoCE benchmark callback requires materialized runtime state")
        device = state.runtime.device
        fill_value = float(rank + 1)
        expected_sum = float(world_size * (world_size + 1) // 2)

        if surface == "AllReduce.all_reduce":
            inp = torch.empty(shape, dtype=dtype, device=device)
            out = torch.empty_like(inp)

            def _produce() -> None:
                inp.fill_(fill_value)

            def _reset() -> None:
                out.zero_()

            def _validate() -> None:
                if out.shape != inp.shape or out.dtype != inp.dtype:
                    raise AssertionError("RoCE all_reduce output shape/dtype mismatch")
                if out.is_floating_point() and not bool(torch.isfinite(out).all()):
                    raise AssertionError("RoCE all_reduce output contains non-finite values")
                expected = torch.full_like(out, expected_sum, dtype=torch.float32)
                if not torch.allclose(out.float(), expected, rtol=1e-2, atol=1e-2):
                    raise AssertionError(
                        f"RoCE all_reduce benchmark sum mismatch; expected {expected_sum}"
                    )

            return PreparedCall(
                run=lambda: state.all_reduce(inp, out=out),
                output=out,
                produce=_produce,
                reset=_reset,
                validate=_validate,
            )

        if surface in ("AllReduce.all_gather", "AllReduce.gather_shards"):
            inp = torch.empty(shape, dtype=dtype, device=device)
            out_shape = (shape[0] * world_size, *shape[1:])
            out = torch.empty(out_shape, dtype=dtype, device=device)
            runner = (
                (lambda: state.all_gather(inp, out=out))
                if surface == "AllReduce.all_gather"
                else (lambda: state.gather_shards(inp, out=out))
            )

            def _produce() -> None:
                inp.fill_(fill_value)

            def _reset() -> None:
                out.zero_()

            def _validate() -> None:
                if tuple(out.shape) != out_shape or out.dtype != inp.dtype:
                    raise AssertionError(f"{surface} output shape/dtype mismatch")
                for src_rank in range(world_size):
                    shard = out[src_rank * shape[0] : (src_rank + 1) * shape[0]]
                    expected = torch.full_like(shard, float(src_rank + 1), dtype=torch.float32)
                    if not torch.allclose(shard.float(), expected, rtol=1e-2, atol=1e-2):
                        raise AssertionError(f"{surface} shard mismatch for rank {src_rank}")

            return PreparedCall(
                run=runner,
                output=out,
                produce=_produce,
                reset=_reset,
                validate=_validate,
            )

        if surface == "AllReduce.reduce_scatter":
            if shape[0] % world_size != 0:
                raise ValueError("RoCE reduce_scatter requires dim 0 divisible by world_size")
            inp = torch.empty(shape, dtype=dtype, device=device)
            out_shape = (shape[0] // world_size, *shape[1:])
            out = torch.empty(out_shape, dtype=dtype, device=device)

            def _produce() -> None:
                inp.fill_(fill_value)

            def _reset() -> None:
                out.zero_()

            def _validate() -> None:
                if tuple(out.shape) != out_shape or out.dtype != inp.dtype:
                    raise AssertionError("RoCE reduce_scatter output shape/dtype mismatch")
                expected = torch.full_like(out, expected_sum, dtype=torch.float32)
                if not torch.allclose(out.float(), expected, rtol=1e-2, atol=1e-2):
                    raise AssertionError(
                        f"RoCE reduce_scatter sum mismatch; expected {expected_sum}"
                    )

            return PreparedCall(
                run=lambda: state.reduce_scatter(inp, out=out),
                output=out,
                produce=_produce,
                reset=_reset,
                validate=_validate,
            )

        # AllReduce.all_gather_varlen
        source = torch.empty(shape, dtype=dtype, device=device)
        nbytes = source.numel() * source.element_size()
        counts = torch.full((world_size,), nbytes, dtype=torch.int64, device=device)
        out = torch.empty((world_size, nbytes), dtype=torch.uint8, device=device)

        def _produce() -> None:
            source.fill_(fill_value)
            counts.fill_(nbytes)

        def _reset() -> None:
            out.zero_()

        def _validate() -> None:
            if tuple(out.shape) != (world_size, nbytes):
                raise AssertionError("RoCE all_gather_varlen output shape mismatch")
            for src_rank in range(world_size):
                row = out[src_rank].view(dtype)
                expected = torch.full_like(row, float(src_rank + 1), dtype=torch.float32)
                if not torch.allclose(row.float(), expected, rtol=1e-2, atol=1e-2):
                    raise AssertionError(
                        f"RoCE all_gather_varlen row mismatch for rank {src_rank}"
                    )

        return PreparedCall(
            run=lambda: state.all_gather_varlen(source, counts, out=out),
            output=out,
            produce=_produce,
            reset=_reset,
            validate=_validate,
        )

    return _build


def plan(
    query: RoceQuery | RoceHubSpokeQuery,
    *,
    runtime,
    invocation: FrozenMapping = FrozenMapping(),
    override=None,
) -> Plan:
    if isinstance(query, RoceHubSpokeQuery):
        return plan_hub_spoke(
            query, runtime=runtime, invocation=invocation, override=override
        )
    from .roce_oneshot import RoceOneshotAllReduce

    if not isinstance(query, RoceQuery) or not isinstance(
        runtime, RoceOneshotAllReduce
    ):
        raise TypeError("RoCE plan requires query and caller runtime")
    if (
        query.world_size != runtime.world_size
        or query.rank != runtime.rank
        or tuple(query.hca_names) != tuple(runtime.hca_names)
    ):
        raise ValueError("RoCE query differs from established runtime")
    if invocation:
        raise ValueError("RoCE invocation belongs in query")
    payload = TUNING.encode_query(query)

    def jobs(config, device):
        job_args = [
            "b12x.comm.roce._preparation:compile_roce",
            payload,
            CompileJob.DEVICE_ORDINAL,
        ]
        if isinstance(config, RoceConfig):
            job_args.append(_compile_config_dict(config))
        return (CompileJob.create(*job_args),)

    def materialize(selection, device):
        selected_cfg = selection.config if selection is not None else None
        if isinstance(selected_cfg, RoceConfig):
            programs = compile_roce(
                payload, device.ordinal, _compile_config_dict(selected_cfg)
            )
        else:
            programs = compile_roce(payload, device.ordinal)
        load_programs(programs)
        gather = programs["gather"]
        runtime._prepare_scratch(padded_gather=True)
        return _PreparedRoce(
            runtime,
            {
                key: value
                for key, value in programs.items()
                if isinstance(key, torch.dtype)
            },
            gather,
            {
                key[1]: value
                for key, value in programs.items()
                if isinstance(key, tuple) and key[0] == "twoshot"
            },
            programs.get("varlen"),
            {
                key: value
                for key, value in programs.items()
                if isinstance(key, tuple) and key[0] in _scatter_gather_operations()
            },
            {
                key[1]: value
                for key, value in programs.items()
                if isinstance(key, tuple) and key[0] == "ring2"
            },
            {
                key: value
                for key, value in programs.items()
                if isinstance(key, tuple)
                and key[0] in _ring_scatter_gather_operations(include_rsag=True)
            },
            selected_config=selected_cfg if isinstance(selected_cfg, RoceConfig) else None,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
        _benchmark_call=_roce_benchmark_call(query),
        _device=runtime.device,
    )


def query_from_runtime(
    runtime,
    *,
    surface,
    call,
    topology,
    peer_hosts,
    hca_names=None,
    link_speed_gbps: int | None = None,
    traffic_class: int | None = None,
):
    """Build the RoCE query for an established runtime; ``hca_count`` is the runtime's rail count."""
    if traffic_class is None:
        proxy = getattr(runtime, "_proxy", None)
        tc_val = getattr(proxy, "traffic_class", None)
        if tc_val is None:
            tc_val = getattr(runtime, "traffic_class", None)
    else:
        if isinstance(traffic_class, bool) or not isinstance(traffic_class, int) or not 0 <= traffic_class <= 255:
            raise ValueError(f"traffic_class must be an int in 0..255, got {traffic_class!r}")
        tc_val = traffic_class
    if tc_val is not None:
        if isinstance(tc_val, bool) or not isinstance(tc_val, int) or not 0 <= tc_val <= 255:
            raise ValueError(f"runtime traffic_class must be an int in 0..255, got {tc_val!r}")

    if link_speed_gbps is None:
        ls_val = getattr(runtime, "link_speed_gbps", None)
    else:
        if isinstance(link_speed_gbps, bool) or not isinstance(link_speed_gbps, int) or link_speed_gbps <= 0:
            raise ValueError(f"link_speed_gbps must be a positive int, got {link_speed_gbps!r}")
        ls_val = link_speed_gbps
    if ls_val is not None:
        if isinstance(ls_val, bool) or not isinstance(ls_val, int) or ls_val <= 0:
            raise ValueError(f"runtime link_speed_gbps must be a positive int, got {ls_val!r}")

    raw_pipe_threshold = getattr(runtime, "pipe_threshold", None)
    pipe_threshold = (
        int(raw_pipe_threshold)
        if raw_pipe_threshold is not None and int(raw_pipe_threshold) > 0
        else None
    )
    raw_max_size = getattr(runtime, "max_size", None)
    setup = {
        "threads": runtime._threads,
        "slots": runtime._layout.slots,
        "flag_stride": runtime._layout.flag_stride,
        "hca_count": runtime.rail_count,
        "max_size": None if raw_max_size is None else int(raw_max_size),
        "pipe_bytes": int(runtime.pipe_bytes),
        "pipe_threshold": pipe_threshold,
        # Chunk-flag capacity of the two-shot path; 0 when the runtime has none.
        "pipe_chunks": runtime._layout.max_chunks if runtime.pipe_bytes else 0,
        # Chunk-flag capacity of the variable-length all-gather; 0 without one.
        "varlen_chunks": runtime._layout.varlen_max_chunks
        if runtime.max_varlen_bytes
        else 0,
        # 4-rank closed-ring two-step split-buffer all-reduce support.
        "ring2": bool(
            runtime.world_size == 4 and runtime.ring and not runtime.ring_open
        ),
        # Preserve None when unknown so unknown metadata never collides with 0.
        "link_speed_gbps": ls_val,
        "traffic_class": tc_val,
    }
    if getattr(runtime, "ring_rs_ag", False):
        setup["ring_rs_ag"] = True
        if getattr(runtime, "ring_rsag_allreduce", False):
            setup["ring_rsag_allreduce"] = True
    return RoceQuery(
        surface=surface,
        world_size=runtime.world_size,
        rank=runtime.rank,
        topology=topology,
        peer_hosts=tuple(peer_hosts),
        hca_names=tuple(runtime.hca_names if hca_names is None else hca_names),
        call=FrozenMapping(call),
        setup=FrozenMapping(setup),
    )


__all__ = [
    "plan",
    "prepared_call",
    "prepared_gather_call",
    "prepared_gather_shards_call",
    "prepared_reduce_scatter_call",
    "prepared_varlen_call",
    "query_from_runtime",
]
