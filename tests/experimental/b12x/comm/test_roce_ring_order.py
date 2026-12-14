"""Verify ring_service keeps a relayed stripe's readiness flag behind earlier chunks."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def ring_order_driver(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("RoCE ring ordering checks require a C compiler")
    root = Path(__file__).resolve().parents[4]
    source = root / "flashinfer/experimental/b12x/comm/roce/_roce_proxy.c"
    harness = Path(__file__).with_name("_roce_ring_order.c")
    driver = tmp_path_factory.mktemp("roce-ring-order") / "driver"
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-O2",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{source}"',
            str(harness),
            "-libverbs",
            "-o",
            str(driver),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return driver


@pytest.mark.parametrize(
    "case",
    [
        "interleaved_pass1",
        "pass2_bound_wrap",
        "intermediate_hop",
        "idle_fast_path",
        "queue_capacity",
    ],
)
def test_ring_service_preserves_serial_order(ring_order_driver, case):
    result = subprocess.run(
        [str(ring_order_driver), case],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.stdout.strip() == f"PASS {case}"
