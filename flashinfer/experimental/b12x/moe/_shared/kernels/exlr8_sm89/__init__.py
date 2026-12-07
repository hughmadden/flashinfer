"""Native SM89 (Ada) & SM120/SM121 (Blackwell) EXLR8-V2 (`mul1`) & ExLlamaV3 (`mcg`) EP4/EP8 MoE kernels."""

from .ergo_exlr8_ep8_sm89 import (
    ERGO_RMS_EPS,
    ERGO_ROUTED_SCALE,
    MAX_LOCAL_EXPERTS,
    Exlr8Ep8Workspace,
    PreparedExlr8Ep8RoutedExperts,
    build_shared_static_tasks,
    compile_exlr8_ep8_cubin,
    cubin_arch_for_capability,
    cubin_cache_dir,
    decode_tiles_gpu,
    default_prefill_r_cap,
    get_shared_workspace,
    load_exlr8_ep8_functions,
    max_tasks_bound,
    pack_exl3_elastic_slab,
    prefill_dyn_smem_bytes,
    repack_exl3_trellis_down,
    repack_exl3_trellis_up,
    run_exlr8_ep8_moe,
    run_exlr8_shared_mlp,
    select_default_plan,
    select_shared_plan,
)

# SM120 / EP-agnostic convenience aliases (keep exlr8_sm89 import path 100% compatible)
Exlr8Workspace = Exlr8Ep8Workspace
PreparedExlr8RoutedExperts = PreparedExlr8Ep8RoutedExperts
compile_exlr8_cubin = compile_exlr8_ep8_cubin
load_exlr8_functions = load_exlr8_ep8_functions
run_exlr8_moe = run_exlr8_ep8_moe

__all__ = [
    "ERGO_RMS_EPS",
    "ERGO_ROUTED_SCALE",
    "MAX_LOCAL_EXPERTS",
    "Exlr8Ep8Workspace",
    "Exlr8Workspace",
    "PreparedExlr8Ep8RoutedExperts",
    "PreparedExlr8RoutedExperts",
    "build_shared_static_tasks",
    "compile_exlr8_cubin",
    "compile_exlr8_ep8_cubin",
    "cubin_arch_for_capability",
    "cubin_cache_dir",
    "decode_tiles_gpu",
    "default_prefill_r_cap",
    "get_shared_workspace",
    "load_exlr8_ep8_functions",
    "load_exlr8_functions",
    "max_tasks_bound",
    "pack_exl3_elastic_slab",
    "prefill_dyn_smem_bytes",
    "repack_exl3_trellis_down",
    "repack_exl3_trellis_up",
    "run_exlr8_ep8_moe",
    "run_exlr8_moe",
    "run_exlr8_shared_mlp",
    "select_default_plan",
    "select_shared_plan",
]
