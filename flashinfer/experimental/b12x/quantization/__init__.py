"""Quantization ops for b12x.

- ``mxfp8``: BF16/FP16 rows -> dense-GEMM MXFP8 layout (one-shot CuTe kernel).
- ``mla_norm_mxfp8``: split query/KV RMS normalization and BF16-seam MXFP8 rows.
- ``nvfp4``: BF16 -> packed NVFP4 + e4m3 MMA-layout scales (TMA tile kernel;
  revived by the CUTLASS DSL 4.6 migration).
"""

from __future__ import annotations

import importlib
from typing import Any

_OP_MODULES = ("mxfp8", "mla_norm_mxfp8", "nvfp4", "hexint")
_LAZY_HELPERS: dict[str, tuple[str, str]] = {
    "swizzle_block_scale": (".._lib.intrinsics.reference", "swizzle_block_scale"),
    "block_codec": (".._lib.quant.block_codec", "block_codec"),
    "lut_e4m3_direct_table": (".._lib.quant.lut_e4m3", "lut_e4m3_direct_table"),
    "lut_e4m3_direct_table_resident": (
        ".._lib.quant.lut_e4m3",
        "lut_e4m3_direct_table_resident",
    ),
    "lut_e4m3_value_table_resident": (
        ".._lib.quant.lut_e4m3",
        "lut_e4m3_value_table_resident",
    ),
    "expand_source_scales": (".._lib.quant._csf_prepare", "expand_source_scales"),
    "validate_csf_source": (".._lib.quant._csf_prepare", "validate_source"),
    "prepare_csf_payload": (".._lib.quant._csf_prepare", "prepare_csf_payload"),
    "encode_csf_source": (".._lib.quant.csf_encode", "encode_csf_source"),
}


def __getattr__(name: str) -> Any:
    if name in _OP_MODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    helper = _LAZY_HELPERS.get(name)
    if helper is not None:
        module_name, attr = helper
        value = getattr(importlib.import_module(module_name, __name__), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*_OP_MODULES, *_LAZY_HELPERS])


__all__ = [*_OP_MODULES, *_LAZY_HELPERS]
