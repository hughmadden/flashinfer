"""SM120-BFIX-02: TRT-LLM MoE allreduce fusion host/static contract.

Upstream local-inference-lab/flashinfer PR #531.  CPU-only checks:
1. both dispatch lambdas explicitly return cudaSuccess and compile under
   -O3 -Werror=return-type;
2. the finalize Lamport kernel polls its local rank inbox
   (comm.data_bufs[params.rank]), never remote peer buffers comm.data_bufs[r].
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest


_HEADER = (
    Path(__file__).resolve().parents[2]
    / "include"
    / "flashinfer"
    / "comm"
    / "trtllm_moe_allreduce_fusion.cuh"
)


def _extract_brace_block(src: str, anchor: str) -> str:
    start = src.index(anchor)
    open_idx = src.index("{", start)
    depth = 0
    for idx in range(open_idx, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unbalanced braces for {anchor}")


def _available_cpp_compilers() -> list[str]:
    compilers: list[str] = []
    for name in ("g++", "clang++"):
        path = shutil.which(name)
        if path is not None:
            compilers.append(path)
    return compilers


def test_dispatch_op_lambdas_explicitly_return_cuda_success() -> None:
    src = _HEADER.read_text(encoding="utf-8")
    for op_name in (
        "moereduction_allreduce_fusion_op(",
        "moefinalize_allreduce_fusion_op(",
    ):
        body = _extract_brace_block(src, f"cudaError_t {op_name}")
        assert re.search(
            r"FLASHINFER_CUDA_CALL\([\s\S]*?\);\s*return\s+cudaSuccess;\s*\}\);",
            body,
        ), f"{op_name} dispatch lambda must explicitly return cudaSuccess"


def test_moefinalize_lamport_polls_local_rank_inbox() -> None:
    src = _HEADER.read_text(encoding="utf-8")
    body = _extract_brace_block(
        src, "moefinalize_allreduce_fusion_kernel_oneshot_lamport("
    )
    inline_local = re.search(
        r"load_global_volatile\(\s*reinterpret_cast<T\*>\(comm\.data_bufs\[params\.rank\]\)",
        body,
    )
    aliased_local = re.search(
        r"inbox\s*=\s*reinterpret_cast<T\*>\(comm\.data_bufs\[params\.rank\]\)",
        body,
    ) and re.search(r"load_global_volatile\(\s*inbox\b", body)
    assert inline_local or aliased_local, (
        "moefinalize Lamport load must read from local rank inbox "
        "comm.data_bufs[params.rank]"
    )
    assert not re.search(
        r"load_global_volatile\(\s*reinterpret_cast<T\*>\(comm\.data_bufs\[r\]\)",
        body,
    ), "moefinalize Lamport load must not poll remote peer inbox comm.data_bufs[r]"


@pytest.mark.parametrize("compiler", _available_cpp_compilers())
def test_extracted_dispatch_lambdas_compile_and_execute_strictly(
    tmp_path: Path, compiler: str
) -> None:
    src = _HEADER.read_text(encoding="utf-8")
    red_op = _extract_brace_block(src, "cudaError_t moereduction_allreduce_fusion_op(")
    fin_op = _extract_brace_block(src, "cudaError_t moefinalize_allreduce_fusion_op(")
    red_lambda = _extract_brace_block(red_op, "[&]() -> cudaError_t")
    fin_lambda = _extract_brace_block(fin_op, "[&]() -> cudaError_t")

    harness = f"""
#include <cassert>

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorNotSupported = 801;
constexpr cudaError_t cudaErrorInvalidValue = 1;
#define CUDA_VERSION 13000
#define FLASHINFER_CHECK(cond, msg) do {{ if (!(cond)) return cudaErrorInvalidValue; }} while (0)
#define FLASHINFER_CUDA_CALL(func) do {{ cudaError_t e = (func); if (e != cudaSuccess) return e; }} while (0)

template <typename T, int N, bool A, bool R, bool M, bool Q>
__attribute__((noinline)) cudaError_t moereduction_allreduce_fusion_kernel_launcher(int, bool) {{
  return cudaSuccess;
}}
template <typename T, int N, bool R, bool M, bool Q>
__attribute__((noinline)) cudaError_t moefinalize_allreduce_fusion_kernel_launcher(int, bool) {{
  return cudaSuccess;
}}

int main() {{
  using T = float;
  constexpr int N_RANKS = 4;
  constexpr bool AR = false, RES = true, RMS = true, QUANT = false;
  int params = 0;
  bool launch_with_pdl = false;
  auto red_fn = {red_lambda};
  auto fin_fn = {fin_lambda};
  assert(red_fn() == cudaSuccess);
  assert(fin_fn() == cudaSuccess);
  return 0;
}}
"""
    cpp_path = tmp_path / "host_check.cpp"
    bin_path = tmp_path / "host_check"
    cpp_path.write_text(harness, encoding="utf-8")

    compile_cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Werror=return-type",
        str(cpp_path),
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"{compiler} failed:\n{res.stderr}"

    run_res = subprocess.run(
        [str(bin_path)], capture_output=True, text=True, check=False
    )
    assert run_res.returncode == 0, f"host harness failed:\n{run_res.stderr}"
