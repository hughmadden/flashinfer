"""Shared SM89 cubin program carrier and device/SM query helpers for HexInt."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.sm80_pipeline import target_arch_major_minor
from b12x._lib.utils.device import active_sm_count_limit, get_num_sm, get_visible_sm_count

_DEFAULT_SM_COUNT_SM89 = 114  # RTX 4090 D (AD102)


@dataclass(frozen=True)
class Sm89CubinProgram:
    """Program carrier compatible with ``b12x._lib.compile_plan`` ownership."""

    name: str
    arch: str
    digest: str
    __b12x_programs__: tuple[object, ...] = ()
    __b12x_dependencies__: tuple[object, ...] = ()


def target_sm89_capability(device: object = None) -> tuple[int, int]:
    """Resolve the (major, minor) SM capability to compile the cubin for."""
    cc = getattr(device, "compute_capability", None)
    if cc is not None:
        return int(cc[0]), int(cc[1])
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.type == "cuda":
        if torch.cuda.is_available():
            ordinal = (
                torch.cuda.current_device()
                if device.index is None
                else int(device.index)
            )
            cap = torch.cuda.get_device_capability(ordinal)
            return int(cap[0]), int(cap[1])
    elif isinstance(device, int) and not isinstance(device, bool):
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(int(device))
            return int(cap[0]), int(cap[1])
    major, minor = target_arch_major_minor()
    if major < 9:
        return int(major), int(minor)
    return 8, 9


def _fallback_sm_count() -> int:
    limit = active_sm_count_limit(None)
    return min(_DEFAULT_SM_COUNT_SM89, limit) if limit is not None else _DEFAULT_SM_COUNT_SM89


def _sm_count_for(device: torch.device | int | str | None = None) -> int:
    """Return usable SM count for ``device`` (respecting Green Contexts / SM caps), falling back to 114."""
    if not torch.cuda.is_available():
        return _fallback_sm_count()
    if device is None:
        ordinal = int(torch.cuda.current_device())
        return max(1, int(get_visible_sm_count(ordinal)))
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return _fallback_sm_count()
        ordinal = (
            int(torch.cuda.current_device())
            if device.index is None
            else int(device.index)
        )
        return max(1, int(get_visible_sm_count(ordinal)))
    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            return _fallback_sm_count()
        return max(1, int(get_visible_sm_count(int(device))))
    return _fallback_sm_count()


def _physical_sm_count_for(device: torch.device | int | str | None = None) -> int:
    """Return the physical SM count for ``device``, ignoring Green Contexts / SM caps."""
    if not torch.cuda.is_available():
        return _DEFAULT_SM_COUNT_SM89
    if device is None:
        ordinal = int(torch.cuda.current_device())
    elif isinstance(device, str):
        resolved = torch.device(device)
        if resolved.type != "cuda":
            return _DEFAULT_SM_COUNT_SM89
        ordinal = (
            int(torch.cuda.current_device())
            if resolved.index is None
            else int(resolved.index)
        )
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return _DEFAULT_SM_COUNT_SM89
        ordinal = (
            int(torch.cuda.current_device())
            if device.index is None
            else int(device.index)
        )
    elif isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            return _DEFAULT_SM_COUNT_SM89
        ordinal = int(device)
    else:
        return _DEFAULT_SM_COUNT_SM89
    return max(1, int(get_num_sm(torch.device("cuda", ordinal))))


__all__ = [
    "Sm89CubinProgram",
    "_DEFAULT_SM_COUNT_SM89",
    "_sm_count_for",
    "_physical_sm_count_for",
    "target_sm89_capability",
]
