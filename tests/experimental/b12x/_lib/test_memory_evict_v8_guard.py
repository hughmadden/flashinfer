"""CPU contract and PTX emission tests for pre-Hopper v8->2xv4 evict load guards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_PTX_PROBE_SCRIPT = """
import os
import sys
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int64, Uint32

from b12x._lib.intrinsics.memory import (
    ld_global_evict_v8_u32,
    ld_global_nc_evict_v8_u32,
)
from b12x._lib.utils.pointers import make_ptr


class _EvictV8Probe:
    def __init__(self, nc: bool):
        self.nc = bool(nc)

    @cute.jit
    def __call__(self, src: cute.Pointer, dst: cute.Pointer, stream: cuda.CUstream):
        self.kernel(src, dst).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, src: cute.Pointer, dst: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        base = Int64(src.toint()) + Int64(tid) * Int64(32)
        if cutlass.const_expr(self.nc):
            v0, v1, v2, v3, v4, v5, v6, v7 = ld_global_nc_evict_v8_u32(base)
        else:
            v0, v1, v2, v3, v4, v5, v6, v7 = ld_global_evict_v8_u32(base)
        acc = (v0 ^ v1) ^ (v2 ^ v3) ^ (v4 ^ v5) ^ (v6 ^ v7)
        dst_tensor = cute.make_tensor(dst, cute.make_layout((32,), stride=(1,)))
        dst_tensor[tid] = acc


arch = os.environ["CUTE_DSL_ARCH"]
nc = sys.argv[1] == "nc"
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
cute.compile(
    _EvictV8Probe(nc=nc),
    make_ptr(Uint32, 32, cute.AddressSpace.gmem, assumed_align=32),
    make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
    cuda.CUstream(0),
    options=f"--keep-ptx --gpu-arch {arch} --dump-dir {out_dir}",
)
"""


def _compile_probe_ptx(tmp_path: Path, arch: str, *, nc: bool) -> str:
    tag = f"{arch}_{'nc' if nc else 'coh'}"
    out_dir = tmp_path / tag
    probe_script = tmp_path / f"probe_{tag}.py"
    probe_script.write_text(_PTX_PROBE_SCRIPT, encoding="utf-8")
    env = dict(os.environ)
    env["CUTE_DSL_ARCH"] = arch
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(probe_script), "nc" if nc else "coh", str(out_dir)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"CuTe-DSL PTX compile failed for {tag}:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "DSLWarning" not in proc.stderr and "DSLWarning" not in proc.stdout, (
        f"unexpected DSLWarning for {tag}:\n{proc.stderr}\n{proc.stdout}"
    )
    ptx_files = sorted(out_dir.glob("*.ptx"))
    assert len(ptx_files) == 1, f"expected 1 PTX file in {out_dir}, got {ptx_files}"
    return ptx_files[0].read_text(encoding="utf-8")


def test_pre_hopper_evict_v8_delegates_to_two_v4_loads(monkeypatch: pytest.MonkeyPatch):
    """When target_is_pre_hopper() is True, v8 helpers emit two 16B-offset v4 loads."""
    import b12x._lib.intrinsics.memory as mem
    import b12x._lib.sm80_pipeline as sm80

    monkeypatch.setattr(sm80, "target_is_pre_hopper", lambda: True)

    nc_calls: list[int] = []
    coh_calls: list[int] = []

    def fake_nc_v4(ptr, *, loc=None, ip=None):
        nc_calls.append(int(ptr))
        base = len(nc_calls) * 10
        return (base, base + 1, base + 2, base + 3)

    def fake_coh_v4(ptr, *, loc=None, ip=None):
        coh_calls.append(int(ptr))
        base = len(coh_calls) * 100
        return (base, base + 1, base + 2, base + 3)

    monkeypatch.setattr(mem, "ld_global_nc_evict_v4_u32", fake_nc_v4)
    monkeypatch.setattr(mem, "ld_global_evict_v4_u32", fake_coh_v4)
    monkeypatch.setattr(mem, "Int64", int)

    nc_out = mem.ld_global_nc_evict_v8_u32(64)
    coh_out = mem.ld_global_evict_v8_u32(128)

    assert nc_calls == [64, 80]
    assert nc_out == (10, 11, 12, 13, 20, 21, 22, 23)
    assert coh_calls == [128, 144]
    assert coh_out == (100, 101, 102, 103, 200, 201, 202, 203)


@pytest.mark.parametrize("nc", [True, False], ids=["nc", "coherent"])
def test_sm89_evict_v8_emits_two_v4_and_zero_v8_ptx(tmp_path: Path, nc: bool):
    """SM89 (pre-Hopper) PTX must emit 0 .v8 loads and two L1::evict_first.v4.u32 loads."""
    ptx = _compile_probe_ptx(tmp_path, "sm_89", nc=nc)
    expected_v4 = (
        "ld.global.nc.L1::evict_first.v4.u32"
        if nc
        else "ld.global.L1::evict_first.v4.u32"
    )
    assert ".target sm_89" in ptx
    assert ".v8." not in ptx
    assert ptx.count(expected_v4) == 2
    assert ", 16;" in ptx


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
@pytest.mark.parametrize("nc", [True, False], ids=["nc", "coherent"])
def test_blackwell_evict_v8_emits_single_v8_b32_ptx(
    tmp_path: Path, arch: str, nc: bool
):
    """SM120a/SM121a PTX must retain the exact single L2::evict_first.v8.b32 load."""
    ptx = _compile_probe_ptx(tmp_path, arch, nc=nc)
    expected_v8 = (
        "ld.global.nc.L2::evict_first.v8.b32"
        if nc
        else "ld.global.L2::evict_first.v8.b32"
    )
    assert f".target {arch}" in ptx
    assert ptx.count(expected_v8) == 1
    assert "evict_first.v4" not in ptx
