"""Lazy CUDA-device detection for preparation sessions."""

from __future__ import annotations

from dataclasses import dataclass

from .types import DeviceIdentity


@dataclass(frozen=True)
class DetectedDevice:
    ordinal: int | None
    identity: DeviceIdentity | None
    uuid: str | None = None
    max_shared_memory_per_block: int | None = None
    max_shared_memory_per_multiprocessor: int | None = None
    physical_sm_count: int | None = None
    l2_cache_bytes: int | None = None

    # Tuning contracts historically accepted a portable ``DeviceIdentity`` but
    # need target-device semantics (notably the CUDA ordinal for per-device SM
    # caps) while planning.  Expose the identity fields on the detected-device
    # wrapper so it can be passed through those contracts without dropping the
    # ordinal.
    @property
    def vendor(self) -> str | None:
        return None if self.identity is None else self.identity.vendor

    @property
    def compute_capability(self) -> tuple[int, int] | None:
        return None if self.identity is None else self.identity.compute_capability

    @property
    def sm_count(self) -> int | None:
        return None if self.identity is None else self.identity.sm_count

    @property
    def product_name(self) -> str | None:
        return None if self.identity is None else self.identity.product_name


def tuning_device(device: object | None) -> object | None:
    """Return a target-aware device facade for tuning callbacks.

    A detected device keeps its ordinal while still exposing the identity
    attributes expected by tuning contracts.  An unidentified device maps to
    ``None`` exactly like the previous ``DetectedDevice.identity`` handoff.
    """
    if device is None:
        return None
    identity = getattr(device, "identity", device)
    if identity is None:
        return None
    return device


_DEVICE_CACHE: dict[int, DeviceIdentity] = {}
_DEVICE_UUID_CACHE: dict[int, str] = {}
_DEVICE_SHARED_MEMORY_CACHE: dict[int, int] = {}
_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE: dict[int, int] = {}
_DEVICE_L2_CACHE: dict[int, int] = {}


def detect_device(device: object | None = None) -> DetectedDevice:
    """Resolve one CUDA device without importing torch at package import."""

    try:
        import torch
    except ImportError:
        return DetectedDevice(ordinal=None, identity=None)
    if not torch.cuda.is_available():
        return DetectedDevice(ordinal=None, identity=None)
    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            return DetectedDevice(ordinal=None, identity=None)
        resolved = torch.device("cuda", int(device))
    else:
        resolved = torch.device("cuda" if device is None else device)
    if resolved.type != "cuda":
        return DetectedDevice(ordinal=None, identity=None)
    ordinal = resolved.index
    if ordinal is None:
        ordinal = int(torch.cuda.current_device())
    identity = _DEVICE_CACHE.get(ordinal)
    uuid = _DEVICE_UUID_CACHE.get(ordinal)
    max_shared_memory = _DEVICE_SHARED_MEMORY_CACHE.get(ordinal)
    max_multiprocessor_shared_memory = _DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE.get(
        ordinal
    )
    l2_cache_bytes = _DEVICE_L2_CACHE.get(ordinal)
    if (
        identity is None
        or uuid is None
        or max_shared_memory is None
        or max_multiprocessor_shared_memory is None
    ):
        properties = torch.cuda.get_device_properties(ordinal)
        if identity is None:
            identity = DeviceIdentity(
                vendor="nvidia",
                compute_capability=(
                    int(properties.major),
                    int(properties.minor),
                ),
                sm_count=int(properties.multi_processor_count),
                product_name=str(properties.name),
            )
            _DEVICE_CACHE[ordinal] = identity
        if uuid is None:
            uuid = str(properties.uuid).strip()
            if not uuid:
                raise RuntimeError("CUDA device UUID is unavailable")
            _DEVICE_UUID_CACHE[ordinal] = uuid
        if max_shared_memory is None:
            max_shared_memory = int(properties.shared_memory_per_block_optin)
            if max_shared_memory <= 0:
                raise RuntimeError("CUDA shared-memory limit is unavailable")
            _DEVICE_SHARED_MEMORY_CACHE[ordinal] = max_shared_memory
        if max_multiprocessor_shared_memory is None:
            max_multiprocessor_shared_memory = int(
                properties.shared_memory_per_multiprocessor
            )
            if max_multiprocessor_shared_memory <= 0:
                raise RuntimeError(
                    "CUDA multiprocessor shared-memory limit is unavailable"
                )
            _DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE[ordinal] = (
                max_multiprocessor_shared_memory
            )
        if l2_cache_bytes is None:
            for name in ("L2_cache_size", "l2_cache_size"):
                candidate = getattr(properties, name, None)
                if candidate is not None and int(candidate) > 0:
                    l2_cache_bytes = int(candidate)
                    _DEVICE_L2_CACHE[ordinal] = l2_cache_bytes
                    break
    from .._lib.utils.device import clamp_sm_count

    physical_sms = int(identity.sm_count)
    effective_sms = clamp_sm_count(ordinal, physical_sms)
    if effective_sms != physical_sms:
        identity = DeviceIdentity(
            vendor=identity.vendor,
            compute_capability=identity.compute_capability,
            sm_count=effective_sms,
            product_name=identity.product_name,
        )
    return DetectedDevice(
        ordinal=ordinal,
        identity=identity,
        uuid=uuid,
        max_shared_memory_per_block=max_shared_memory,
        max_shared_memory_per_multiprocessor=max_multiprocessor_shared_memory,
        physical_sm_count=physical_sms,
        l2_cache_bytes=l2_cache_bytes,
    )


__all__ = ["DetectedDevice", "detect_device", "tuning_device"]
