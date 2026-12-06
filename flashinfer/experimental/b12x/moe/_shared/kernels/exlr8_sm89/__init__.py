"""Native SM89 (Ada / RTX 4090 D) EXLR8-V2 (`mul1`) & ExLlamaV3 (`mcg`) EP8 MoE kernels."""

from .ergo_exlr8_ep8_sm89 import (
    ERGO_RMS_EPS,
    ERGO_ROUTED_SCALE,
    Exlr8Ep8Workspace,
    PreparedExlr8Ep8RoutedExperts,
    build_shared_static_tasks,
    compile_exlr8_ep8_cubin,
    decode_tiles_gpu,
    default_prefill_r_cap,
    load_exlr8_ep8_functions,
    pack_exl3_elastic_slab,
    repack_exl3_trellis_down,
    repack_exl3_trellis_up,
    run_exlr8_ep8_moe,
    run_exlr8_shared_mlp,
    select_shared_plan,
)

__all__ = [
    "ERGO_RMS_EPS",
    "ERGO_ROUTED_SCALE",
    "Exlr8Ep8Workspace",
    "PreparedExlr8Ep8RoutedExperts",
    "build_shared_static_tasks",
    "compile_exlr8_ep8_cubin",
    "decode_tiles_gpu",
    "default_prefill_r_cap",
    "load_exlr8_ep8_functions",
    "pack_exl3_elastic_slab",
    "repack_exl3_trellis_down",
    "repack_exl3_trellis_up",
    "run_exlr8_ep8_moe",
    "run_exlr8_shared_mlp",
    "select_shared_plan",
]
