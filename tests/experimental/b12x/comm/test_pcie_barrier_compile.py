"""Compile the PCIe peer barrier for explicit targets without launching a GPU kernel."""

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
from cutlass import Uint32

from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._dcp_cute_common import block_pair_barrier


@cute.kernel
def _peer_barrier(local: cute.Pointer, peer: cute.Pointer):
    block_pair_barrier(
        (local, peer), self_signal=local, rank=0, world_size=2, max_blocks=1
    )


@cute.jit
def _launch(local: cute.Pointer, peer: cute.Pointer, stream: cuda.CUstream):
    _peer_barrier(local, peer).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@pytest.mark.parametrize(
    "arch,consumer_fence",
    [
        ("sm_89", "fence.acq_rel.sys;"),
        ("sm_90a", "fence.acquire.sys;"),
        ("sm_120a", "fence.acquire.sys;"),
    ],
)
def test_peer_barrier_system_ordering(arch, consumer_fence, tmp_path):
    signal = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    cute.compile(
        _launch,
        signal,
        signal,
        cuda.CUstream(0),
        options=f"--gpu-arch {arch} --keep-ptx --keep-cubin --dump-dir {tmp_path}",
        no_jit_engine=True,
    )
    (assembly,) = tmp_path.glob("*.ptx")
    (binary,) = tmp_path.glob("*.cubin")
    assert binary.read_bytes().startswith(b"\x7fELF")
    ptx = assembly.read_text()
    assert f".target {arch}" in ptx
    # The producer releases all warps' stores before publishing a peer flag.
    # Every warp must acquire after the polling warp rejoins the CTA.
    release = ptx.index("fence.acq_rel.sys;")
    publish = ptx.index("st.release.sys.global.u32")
    poll = ptx.rindex("ld.acquire.sys.global.u32")
    assert release < ptx.index("bar.sync") < publish < poll
    assert poll < ptx.rindex("bar.sync") < ptx.rindex(consumer_fence)
    if arch == "sm_89":
        assert "fence.acquire.sys;" not in ptx
