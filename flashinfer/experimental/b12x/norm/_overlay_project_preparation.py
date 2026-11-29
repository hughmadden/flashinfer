# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepared runtime low-rank overlay projection declarations."""

from dataclasses import dataclass

import torch

from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)


@dataclass(frozen=True, kw_only=True)
class OverlayProjectQuery:
    hidden_size: int
    streams: int = 1
    max_rank: int = 16
    single_request: bool = False

    def __post_init__(self):
        if (
            type(self.hidden_size) is not int
            or not 0 < self.hidden_size <= 2**24
            or self.hidden_size % 4
        ):
            raise ValueError(
                "Overlay projection hidden_size must be a positive multiple of four, at most 2**24"
            )
        if type(self.streams) is not int or not 1 <= self.streams <= 8:
            raise ValueError("Overlay projection streams must be an int in [1, 8]")
        if type(self.max_rank) is not int or not 1 <= self.max_rank <= 64:
            raise ValueError("Overlay projection max_rank must be an int in [1, 64]")
        if type(self.single_request) is not bool:
            raise TypeError("Overlay projection single_request must be a bool")


TUNING = make_fixed_contract(
    component_id="norm.overlay_project",
    query_type=OverlayProjectQuery,
    backend="cute",
)


@program_cache(scope="preparation")
def compile_program(query_payload, ordinal):
    from .overlay_project import _compile

    query = OverlayProjectQuery(**dict(query_payload))
    return _compile(
        query.hidden_size,
        query.streams,
        query.max_rank,
        query.single_request,
        ordinal,
    )


@dataclass(frozen=True)
class OverlayProjectState:
    query: OverlayProjectQuery
    compiled: object

    def run(
        self,
        x,
        requests,
        overlay_slots,
        meta,
        scales,
        pool,
        *,
        site,
        layer,
    ):
        from .overlay_project import _run_state

        return _run_state(
            self,
            x,
            requests,
            overlay_slots,
            meta,
            scales,
            pool,
            site=site,
            layer=layer,
        )


def plan(query, *, device, invocation=FrozenMapping(), override=None):
    if not isinstance(query, OverlayProjectQuery):
        raise TypeError("OverlayProject plan requires OverlayProjectQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("Overlay projection site, layer, and token count are runtime inputs")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("Overlay projection requires CUDA")

    def materialize(selection, detected):
        del selection, detected
        from .overlay_project import _compile

        return OverlayProjectState(
            query,
            _compile(
                query.hidden_size,
                query.streams,
                query.max_rank,
                query.single_request,
                target.index,
            ),
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.norm._overlay_project_preparation:compile_program",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
        _device=target,
    )
