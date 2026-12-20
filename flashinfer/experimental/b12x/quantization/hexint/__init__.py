"""Native SM89 HexInt6 (HX6) & HexInt8 (HX8) quantization & execution ops.

Public contract for unified-buffer SM89 dense ``HX8`` and routed MoE ``HX6``
serving with zero register spills and heliopause-capturable ELF64 cubins.
"""

from __future__ import annotations

from ._sm89_hexint import (
    Sm89CubinProgram,
    compile_sm89_hexint_cubin,
    hx6_linear_out,
    hx6_linear_workspace_bytes,
    hx6_moe_out,
    hx6_moe_workspace_bytes,
    hx8_linear_out,
    hx8_linear_workspace_bytes,
    load_sm89_hexint_functions,
    prepare_hx6_linear_weight,
    prepare_hx6_moe_weights,
    prepare_hx8_linear_weight,
    prepare_sm89_hexint_program,
)
from .reference import (
    apply_rht128_torch,
    dequantize_hx6_weight_torch,
    dequantize_hx8_weight_torch,
    hx6_linear_reference,
    hx6_moe_reference,
    hx8_linear_reference,
    make_rht_signs,
    pack_16x6b_torch,
    pack_rht_signs_u32,
    repack_hx6_reference,
    repack_hx8_reference,
    unpack_16x6b_torch,
    unpack_rht_signs_u32,
)

__all__ = [
    "Sm89CubinProgram",
    "apply_rht128_torch",
    "compile_sm89_hexint_cubin",
    "dequantize_hx6_weight_torch",
    "dequantize_hx8_weight_torch",
    "hx6_linear_out",
    "hx6_linear_reference",
    "hx6_linear_workspace_bytes",
    "hx6_moe_out",
    "hx6_moe_reference",
    "hx6_moe_workspace_bytes",
    "hx8_linear_out",
    "hx8_linear_reference",
    "hx8_linear_workspace_bytes",
    "load_sm89_hexint_functions",
    "make_rht_signs",
    "pack_16x6b_torch",
    "pack_rht_signs_u32",
    "prepare_hx6_linear_weight",
    "prepare_hx6_moe_weights",
    "prepare_hx8_linear_weight",
    "prepare_sm89_hexint_program",
    "repack_hx6_reference",
    "repack_hx8_reference",
    "unpack_16x6b_torch",
    "unpack_rht_signs_u32",
]
