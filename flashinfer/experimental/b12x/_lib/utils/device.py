# Copyright (c) 2025 by the b12x authors.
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

"""CUDA device capabilities and launch geometry."""

from contextlib import contextmanager
import cuda.bindings.driver as cuda
import cutlass
import functools
import os
import sys
import threading
import torch
from b12x._lib.utils.dtypes import _hardware_info_cache, _num_sm_cache


_CAPTURE_MIN_COMPUTE_SMS_LOCAL = threading.local()
_ACTIVE_SM_LIMIT_LOCK = threading.RLock()
_ACTIVE_SM_LIMIT_STACKS: dict[int | None, list[int]] = {}
_ACTIVE_SM_LIMIT_SNAPSHOT: dict[int | None, int] = {}
_TORCH_CURRENT_STREAM = torch.cuda.current_stream
_TORCH_GET_DEVICE_PROPERTIES = torch.cuda.get_device_properties


def _refresh_active_sm_limit_snapshot_locked() -> None:
    global _ACTIVE_SM_LIMIT_SNAPSHOT
    _ACTIVE_SM_LIMIT_SNAPSHOT = {
        key: min(stack) for key, stack in _ACTIVE_SM_LIMIT_STACKS.items() if stack
    }


def _pin_offline_active_sm_limit(ordinal: int, max_sms: int) -> None:
    """Install a permanent process-scoped active SM cap inside an offline compile worker."""
    with _ACTIVE_SM_LIMIT_LOCK:
        _ACTIVE_SM_LIMIT_STACKS.setdefault(int(ordinal), []).append(int(max_sms))
        _refresh_active_sm_limit_snapshot_locked()


def _active_sm_limit_for_ordinal(ordinal: int | None) -> int | None:
    """Return the tightest active SM cap for ``ordinal`` (or process-wide cap), if any."""
    snapshot = _ACTIVE_SM_LIMIT_SNAPSHOT
    if not snapshot:
        return None
    global_limit = snapshot.get(None)
    dev_limit = None if ordinal is None else snapshot.get(int(ordinal))
    if global_limit is None:
        return dev_limit
    if dev_limit is None:
        return global_limit
    return min(global_limit, dev_limit)


def _default_cuda_ordinal() -> int | None:
    if torch.cuda.is_initialized():
        return int(torch.cuda.current_device())
    compiler = sys.modules.get("b12x._lib.compiler") or sys.modules.get(
        "flashinfer.experimental.b12x._lib.compiler"
    )
    if compiler is not None:
        offline = getattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        if offline is not None:
            return int(offline)
    return None


def active_sm_count_limit(
    device: torch.device | int | str | None = None,
) -> int | None:
    """Return the active process-scoped SM cap for ``device``, or ``None`` if uncapped."""
    if device is None:
        return _active_sm_limit_for_ordinal(_default_cuda_ordinal())
    dev, ordinal = _normalize_cuda_device(device)
    if dev is None or ordinal is None:
        return None
    return _active_sm_limit_for_ordinal(ordinal)


def clamp_sm_count(
    device: torch.device | int | str | None,
    physical_sms: int,
    *,
    stream: object | None = None,
    green_sms: int | None = None,
    query_green_ctx: bool = True,
) -> int:
    """Clamp ``physical_sms`` by any active CUDA Green Context and process SM budget."""
    effective = int(physical_sms)
    if device is None:
        ordinal = _default_cuda_ordinal()
    elif isinstance(device, int) and not isinstance(device, bool):
        ordinal = int(device) if device >= 0 else None
    else:
        _, ordinal = _normalize_cuda_device(device)
    if ordinal is None:
        limit = _active_sm_limit_for_ordinal(None)
        return min(effective, limit) if limit is not None else effective
    resolved_green = (
        _active_green_ctx_sm_count(ordinal, stream=stream)
        if (green_sms is None and query_green_ctx)
        else green_sms
    )
    if resolved_green is not None:
        effective = min(effective, int(resolved_green))
    limit = _active_sm_limit_for_ordinal(ordinal)
    if limit is not None:
        effective = min(effective, limit)
    return effective


@contextmanager
def limit_active_sm_count(
    max_sms: int | None,
    *,
    device: torch.device | int | str | None = None,
):
    """Cap active and visible SM counts across this process within the ``with`` scope.

    Used during offline model preparation and CUDA graph capture to reserve SMs
    for serve-time CUDA Green Context partitions (such as the GPU KV codec)
    without switching the primary CUDA context. Because the budget is
    process-wide across threads (unlike thread-local
    :func:`track_capture_min_compute_sms`), it is intended for preparation and
    capture rather than concurrent multi-partition live serving. Nested scopes
    compose monotonically via ``min``. Passing ``max_sms=None`` is a no-op.
    """
    if max_sms is None:
        yield active_sm_count_limit(device)
        return
    if isinstance(max_sms, bool) or not isinstance(max_sms, int) or max_sms <= 0:
        raise ValueError(f"max_sms must be a positive integer or None, got {max_sms!r}")
    if device is None:
        key: int | None = None
    else:
        dev, ordinal = _normalize_cuda_device(device)
        if dev is None or ordinal is None:
            raise ValueError(
                f"limit_active_sm_count requires a CUDA device or None, got {device!r}"
            )
        key = int(ordinal)
    limit = int(max_sms)
    with _ACTIVE_SM_LIMIT_LOCK:
        stack = _ACTIVE_SM_LIMIT_STACKS.setdefault(key, [])
        stack.append(limit)
        _refresh_active_sm_limit_snapshot_locked()
    effective = active_sm_count_limit(device)
    try:
        yield effective
    finally:
        with _ACTIVE_SM_LIMIT_LOCK:
            stack = _ACTIVE_SM_LIMIT_STACKS.get(key)
            if stack:
                # Remove the matching frame from the top even under out-of-order exits.
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == limit:
                        stack.pop(idx)
                        break
                if not stack:
                    _ACTIVE_SM_LIMIT_STACKS.pop(key, None)
            _refresh_active_sm_limit_snapshot_locked()


@contextmanager
def track_capture_min_compute_sms():
    """Track the maximum non-clamped co-resident SM count launched during capture.

    Kernels whose protocols require full-grid SM co-residency without
    cooperative grid clamping (such as Lamport all-reduce/mHC kernels) call
    :func:`record_min_compute_sms` during CUDA graph capture.  Callers read the
    returned box ``box["min_compute_sms"]`` after exiting the scope to record
    the graph's ``min_compute_sms`` floor in the execution manifest.
    """
    stack = getattr(_CAPTURE_MIN_COMPUTE_SMS_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_MIN_COMPUTE_SMS_LOCAL.stack = stack
    entry = {"min_compute_sms": 0}
    stack.append(entry)
    try:
        yield entry
    finally:
        stack.pop()
        if stack and entry["min_compute_sms"] > stack[-1]["min_compute_sms"]:
            stack[-1]["min_compute_sms"] = entry["min_compute_sms"]


def record_min_compute_sms(min_sms: int) -> None:
    """Record a minimum compute-partition SM count on any active capture tracker."""
    stack = getattr(_CAPTURE_MIN_COMPUTE_SMS_LOCAL, "stack", None)
    if not stack:
        return
    value = int(min_sms)
    if value > stack[-1]["min_compute_sms"]:
        stack[-1]["min_compute_sms"] = value


@torch._dynamo.disable
def get_visible_sm_count(
    device: torch.device | int | str,
    *,
    stream: object | None = None,
) -> int:
    """Return usable SM count for ``device``, clamped by any active Green Context or SM budget."""
    physical_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    dev, ordinal = _normalize_cuda_device(device)
    if dev is None or ordinal is None:
        return physical_sms
    return clamp_sm_count(ordinal, physical_sms, stream=stream)


@torch._dynamo.disable
def require_min_compute_sms(
    required_sms: int,
    *,
    device: torch.device | int | str | None = None,
    stream: object | None = None,
    available_sms: int | None = None,
    owner: str = "spin-barrier collective",
) -> None:
    """Validate active SM co-residency and record ``min_compute_sms`` during capture.

    Spin-barrier collectives require all launched CTAs to be simultaneously
    resident on the active SM partition.  When a live CUDA device (or explicit
    ``available_sms`` bound) is present, raises ``ValueError`` before launch if
    ``required_sms`` exceeds the active SM count, and records ``required_sms`` on
    any active :func:`track_capture_min_compute_sms` scope.
    """
    required = int(required_sms)
    if required <= 0:
        raise ValueError(f"{owner} requires a positive CTA count, got {required}")
    if available_sms is not None:
        active_sms: int | None = get_active_sm_count(
            device, stream=stream, available_sms=available_sms
        )
    elif _offline_compile_active() or not torch.cuda.is_available():
        active_sms = None
    elif device is None and stream is None and not torch.cuda.is_initialized():
        active_sms = None
    else:
        dev, ordinal = _normalize_cuda_device(device)
        if dev is None or ordinal is None:
            active_sms = None
        else:
            active_sms = get_active_sm_count(dev, stream=stream)
    if active_sms is not None and required > active_sms:
        raise ValueError(
            f"{owner} requires {required} co-resident SMs, but active SM "
            f"partition exposes {active_sms}"
        )
    record_min_compute_sms(required)


def _offline_compile_active() -> bool:
    if os.environ.get("B12X_OFFLINE_COMPILE_DEVICE_ORDINAL"):
        return True
    compiler = sys.modules.get("b12x._lib.compiler")
    return bool(
        compiler is not None
        and getattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None) is not None
    )


def _normalize_cuda_device(
    device: torch.device | int | str | None,
) -> tuple[torch.device | None, int | None]:
    if device is None:
        if not torch.cuda.is_available():
            return None, None
        idx = int(torch.cuda.current_device())
        return torch.device("cuda", idx), idx
    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            return None, None
        return torch.device("cuda", device), int(device)
    dev = torch.device(device)
    if dev.type != "cuda":
        return dev, None
    idx = dev.index
    if idx is None:
        if not torch.cuda.is_available():
            return dev, None
        idx = int(torch.cuda.current_device())
    return torch.device("cuda", idx), int(idx)


def get_num_sm(device: torch.device) -> int:
    """Return the device SM count without exposing lru_cache to Dynamo."""
    if device.type != "cuda":
        return 1
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    sm_count = _num_sm_cache.get(index)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(index).multi_processor_count
        _num_sm_cache[index] = sm_count
    return sm_count


@torch._dynamo.disable
def _active_green_ctx_sm_count(
    ordinal: int,
    *,
    stream: object | None = None,
) -> int | None:
    """Return the SM count of the active CUDA Green Context for ``stream`` or current context."""
    if _offline_compile_active():
        return None
    raw_stream = cuda_stream_to_int(stream)
    if raw_stream is None:
        try:
            if torch.cuda.is_initialized():
                if torch.cuda.current_stream is _TORCH_CURRENT_STREAM and hasattr(
                    torch._C, "_cuda_getCurrentRawStream"
                ):
                    raw_stream = int(torch._C._cuda_getCurrentRawStream(ordinal))
                else:
                    raw_stream = int(torch.cuda.current_stream(ordinal).cuda_stream)
        except Exception:
            raw_stream = None
    if (
        raw_stream is not None
        and int(raw_stream) != 0
        and hasattr(cuda, "cuStreamGetGreenCtx")
        and hasattr(cuda, "cuGreenCtxGetDevResource")
    ):
        try:
            err, green_ctx = cuda.cuStreamGetGreenCtx(cuda.CUstream(int(raw_stream)))
            if (
                err == cuda.CUresult.CUDA_SUCCESS
                and green_ctx is not None
                and int(green_ctx) != 0
            ):
                err, res = cuda.cuGreenCtxGetDevResource(
                    green_ctx,
                    cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
                )
                if err == cuda.CUresult.CUDA_SUCCESS and int(res.sm.smCount) > 0:
                    return int(res.sm.smCount)
        except Exception:
            pass
    if (
        hasattr(cuda, "cuCtxGetCurrent")
        and hasattr(cuda, "cuCtxGetDevice")
        and hasattr(cuda, "cuCtxGetDevResource")
    ):
        try:
            err, ctx = cuda.cuCtxGetCurrent()
            if err == cuda.CUresult.CUDA_SUCCESS and ctx is not None and int(ctx) != 0:
                dev_err, cu_dev = cuda.cuCtxGetDevice()
                if dev_err == cuda.CUresult.CUDA_SUCCESS and int(cu_dev) == int(
                    ordinal
                ):
                    res_err, res = cuda.cuCtxGetDevResource(
                        ctx,
                        cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
                    )
                    if (
                        res_err == cuda.CUresult.CUDA_SUCCESS
                        and int(res.sm.smCount) > 0
                    ):
                        return int(res.sm.smCount)
        except Exception:
            pass
    return None


@torch._dynamo.disable
def get_active_sm_count(
    device: torch.device | int | str | None = None,
    *,
    stream: object | None = None,
    available_sms: int | None = None,
) -> int:
    """Return active SM count, respecting CUDA Green Contexts and active SM budgets."""
    if available_sms is not None:
        if (
            isinstance(available_sms, bool)
            or not isinstance(available_sms, int)
            or available_sms <= 0
        ):
            raise ValueError(
                f"available_sms must be a positive integer, got {available_sms!r}"
            )
        return clamp_sm_count(device, int(available_sms), query_green_ctx=False)
    dev, ordinal = _normalize_cuda_device(device)
    if dev is None or ordinal is None:
        return 1
    green_sms = _active_green_ctx_sm_count(ordinal, stream=stream)
    active = int(green_sms) if green_sms is not None else int(get_num_sm(dev))
    return clamp_sm_count(ordinal, active, query_green_ctx=False)


def validate_reserve_sms(reserve_sms: int, *, name: str = "reserve_sms") -> int:
    """Validate that ``reserve_sms`` is a non-negative integer (rejecting bool)."""
    if (
        isinstance(reserve_sms, bool)
        or not isinstance(reserve_sms, int)
        or reserve_sms < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer, got {reserve_sms!r}")
    return reserve_sms


def validate_active_sm_count(
    active_sm_count: int, *, name: str = "active_sm_count"
) -> int:
    """Validate that ``active_sm_count`` is a non-negative integer (0 = unpartitioned)."""
    if (
        isinstance(active_sm_count, bool)
        or not isinstance(active_sm_count, int)
        or active_sm_count < 0
    ):
        raise ValueError(
            f"{name} must be a non-negative integer, got {active_sm_count!r}"
        )
    return active_sm_count


def effective_cooperative_sms(
    device: torch.device | int | str | None,
    reserve_sms: int = 0,
    stream: object | None = None,
    *,
    available_sms: int | None = None,
) -> int:
    """Return usable SM count for a cooperative kernel after active-context partitioning and ``reserve_sms``."""
    validate_reserve_sms(reserve_sms)
    if available_sms is None:
        dev, ordinal = _normalize_cuda_device(device)
        if dev is None or ordinal is None:
            return 1
    active_sms = get_active_sm_count(
        device,
        stream=stream,
        available_sms=available_sms,
    )
    if reserve_sms >= active_sms:
        raise ValueError(f"reserve_sms must be in [0, {active_sms}), got {reserve_sms}")
    return active_sms - reserve_sms


@torch._dynamo.disable
def current_cuda_stream() -> cuda.CUstream:
    """Return the current Torch CUDA stream as a CUDA driver stream handle."""
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def cuda_stream_to_int(stream: object | None) -> int | None:
    """Return a raw CUDA stream handle, preserving None as a caller fallback."""
    if stream is None:
        return None
    cuda_stream = getattr(stream, "cuda_stream", None)
    if cuda_stream is not None:
        return int(cuda_stream)
    return int(stream)


def cuda_stream_from_int_or_current(stream_int: int | None) -> cuda.CUstream:
    """Use a supplied raw CUDA stream handle, or fall back to Torch's current stream."""
    if stream_int is None:
        return current_cuda_stream()
    return cuda.CUstream(int(stream_int))


def zero_u32_async(
    tensor: torch.Tensor,
    stream: cuda.CUstream | int | None = None,
) -> None:
    """Asynchronously zero a contiguous 32-bit CUDA tensor on ``stream``.

    Uses ``cuMemsetD32Async`` directly so the memset captures cleanly into CUDA
    graphs and Helios native graph exports without launching a separate kernel.
    """
    nwords = int(tensor.numel())
    if nwords == 0:
        return
    if tensor.element_size() != 4 or not tensor.is_contiguous():
        raise ValueError("zero_u32_async requires a contiguous 32-bit tensor")
    cu_stream = (
        stream
        if isinstance(stream, cuda.CUstream)
        else cuda_stream_from_int_or_current(stream)
    )
    (err,) = cuda.cuMemsetD32Async(tensor.data_ptr(), 0, nwords, cu_stream)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32Async failed with {err}")


def get_hardware_info() -> "cutlass.utils.HardwareInfo":
    """Get cached HardwareInfo singleton.

    HardwareInfo queries CUDA device capabilities, which can be expensive.
    This function caches the singleton to avoid repeated queries.
    """
    global _hardware_info_cache
    if _hardware_info_cache is None:
        _hardware_info_cache = cutlass.utils.HardwareInfo()
    return _hardware_info_cache


@functools.cache
def get_max_active_clusters(cluster_size: int) -> int:
    """Get max active clusters for a given cluster size (cached).

    Args:
        cluster_size: Product of cluster_shape_mn dimensions.

    Returns:
        Maximum number of active clusters supported by hardware.
    """
    if cluster_size == 1:
        # A one-CTA cluster is bounded exactly by the SM count. Avoid the
        # CUTLASS occupancy probe, which requires a live CUDA context only to
        # recover that same value.
        return get_num_sm(torch.device("cuda"))
    return get_hardware_info().get_max_active_clusters(cluster_size)
