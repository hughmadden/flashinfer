# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Reusable dense GEMM buffers."""

from contextlib import contextmanager
from threading import Lock

import torch

from b12x._lib.device_constants import get_device_constant, lookup_device_constant
from b12x._lib.utils.device import cuda_stream_to_int

_ALPHA_ONE_CONSTANT_NAME = "dense.alpha_one"


def _require_current_stream(device, stream):
    """Triton and Torch enqueue on the current stream, unlike raw CuTe launches."""
    if (device.type == "cuda" and device.index != torch.cuda.current_device()) or (
        stream is not None
        and (
            getattr(stream, "device", device) != device
            or cuda_stream_to_int(stream) != torch.cuda.current_stream().cuda_stream
        )
    ):
        raise ValueError("enter the operand device and launch stream before execution")


class _OwnedWorkspace:
    """Protect plan scratch through the last enqueue, not just the GEMM launch."""

    def __init__(self):
        self._lock = Lock()
        self._stream = None

    @contextmanager
    def use(self, workspace, bases=None):
        if workspace is None and bases is None:
            yield workspace, bases
            return
        # A graph can replay on a different stream without calling Python.
        # Allocate in its capture pool, never in eager execution or replay.
        # As for functional outputs, concurrent graphs need distinct pools.
        if torch.cuda.is_current_stream_capturing():
            yield (
                torch.empty_like(workspace) if workspace is not None else None,
                (
                    tuple(torch.empty_like(t) for t in bases)
                    if bases is not None
                    else None
                ),
            )
            return
        # Two host threads can interleave even on one stream. On a change of
        # stream, accept a drained owner without waiting for queued GPU work.
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("owned GEMM workspace already in use")
        try:
            stream = torch.cuda.current_stream()
            if self._stream is None or self._stream.cuda_stream != stream.cuda_stream:
                if self._stream is not None and not self._stream.query():
                    raise RuntimeError(
                        "owned GEMM workspace is busy on another stream; "
                        "provide disjoint workspaces for concurrent executions"
                    )
                self._stream = stream
            yield workspace, bases
        finally:
            self._lock.release()


def _cached_alpha_one(device: torch.device | str) -> torch.Tensor:
    """Return the per-device scalar-one alpha registered as a persistent constant."""
    return get_device_constant(
        _ALPHA_ONE_CONSTANT_NAME,
        device,
        lambda dev, alloc: alloc((1,), dtype=torch.float32, device=dev).fill_(1.0),
    )


def alpha_one_resident(device: torch.device | str) -> torch.Tensor | None:
    """Return the resident scalar-one alpha without allocating a missing entry."""
    return lookup_device_constant(_ALPHA_ONE_CONSTANT_NAME, device)


def _empty_dense_gemm_output(
    m: int,
    n: int,
    l: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Allocate an `[M,N,L]` dense-GEMM output in the layout the kernel writes.

    The CuTe dense GEMM hardcodes ``c_major='n'`` and builds the C tensor from
    the data pointer with order ``(1,0,2)`` -- i.e. it writes the grouped output
    as physical ``[L,M,N]`` (an ``[M,N,L]`` view with strides ``(N,1,M*N)``) and
    ignores the runtime tensor's actual strides. A plain contiguous ``(M,N,L)``
    buffer (strides ``(N*L,L,1)``) would scatter the ``L`` groups to the wrong
    offsets, so back ``L>1`` with ``[L,M,N]`` physical storage. ``L==1`` is the
    same either way. Mirrors ``empty_dense_gemm_mnl_view`` in wo_projection.
    """
    if l > 1:
        return torch.empty((l, m, n), dtype=dtype, device=device).as_strided(
            (m, n, l), (n, 1, m * n)
        )
    return torch.empty((m, n, l), dtype=dtype, device=device)
