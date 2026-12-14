from __future__ import annotations


from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[3]
PCIE_SOURCE = ROOT / "flashinfer/experimental/b12x" / "comm" / "pcie"
POSTED_SOURCE = ROOT / "flashinfer/experimental/b12x" / "comm" / "peer_record_gather"


def test_pcie_collectives_package_only_declared_cuda_sources() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    package_data = config["tool"]["setuptools"].get("package-data", {})

    assert "b12x.comm.pcie" not in package_data
    assert package_data.get("flashinfer.experimental.b12x.comm.pcie") == ["_socket_pairs.cu"]
    assert package_data.get("flashinfer.experimental.b12x.comm.peer_record_gather") == [
        "posted_kernels.cu"
    ]
    assert (PCIE_SOURCE / "_socket_pairs.cu").is_file()
    assert (POSTED_SOURCE / "posted_kernels.cu").is_file()
    assert [p.name for p in PCIE_SOURCE.glob("*.cu")] == ["_socket_pairs.cu"]
    assert not list(PCIE_SOURCE.glob("*.cuh"))
    assert not list(PCIE_SOURCE.glob("*.cpp"))
    for source in PCIE_SOURCE.glob("*.py"):
        text = source.read_text()
        assert "torch.utils.cpp_extension" not in text
        assert "cpp_extension.load" not in text
        assert "load_inline(" not in text
