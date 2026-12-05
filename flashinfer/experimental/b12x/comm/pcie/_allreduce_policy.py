"""Preparation-time crossovers for BF16 PCIe transports (incl. SM89 2-socket TP8)."""

import os

# Graph replay measurements on SM120 GPUs with 188 SMs per device.
TP4_ONESHOT_MAX_BYTES = 24 * 1024
TP4_RSAG_MAX_BYTES = 2 * 1024 * 1024
BF16_TWOSHOT_MIN_BYTES = 64 * 1024
BF16_TWOSHOT_MAX_BYTES = 2 * 1024 * 1024
BF16_TWOSHOT_TP3_MIN_BYTES = 256 * 1024
BF16_TWOSHOT_TP3_MAX_BYTES = 4 * 1024 * 1024


def bf16_twoshot_tp3_enabled() -> bool:
    """Return True when lossless PCIeTwoShotBF16 is enabled for TP3 (>=256 KiB..4 MiB)."""
    raw = os.getenv("B12X_PCIE_BF16_TWOSHOT_TP3", "1").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"unrecognized B12X_PCIE_BF16_TWOSHOT_TP3 value: {raw!r}")


def tp3_bf16_uses_twoshot(nbytes: int, *, max_size: int | None = None) -> bool:
    """Return True when TP3 BF16 all-reduce uses lossless PCIeTwoShotBF16 for ``nbytes``."""
    cap = (
        BF16_TWOSHOT_TP3_MAX_BYTES
        if max_size is None
        else min(int(max_size), BF16_TWOSHOT_TP3_MAX_BYTES)
    )
    return bf16_twoshot_tp3_enabled() and BF16_TWOSHOT_TP3_MIN_BYTES <= nbytes <= cap

# Graph replay measurements on eight SM89 GPUs across a 2-socket (4+4) PCIe Gen4
# x16 direct-attach host (RO=1, ACS OFF):
# - 3-stage Hier-4+4 RSAG beats 2-stage across EVERY token count T=1..8
#   (T=1: 10.02 vs 15.60 us; T=2: 12.61 vs 27.64 us; T=3: 15.19 vs 42.67 us)
#   because intra-socket RS quarters cross-socket xGMI payload before Phase 2.
# - <= 640 KiB (decode/verify/short prefill/Engram):
#   1-CTA serial-1-peer 3-stage Hier-4+4 RSAG (121 us @ 640 KiB vs 1,793 us TwoShot)
# - > 640 KiB (prefill): CE-DMA auto (Dual-Socket Hier4x2 Butterfly <= cap,
#   pipelined 2-Phase Hier4x2 4-Ring + Twin > cap, controlled by B12X_PCIE_DMA_HIER4X2)
TP8_HIER4X2_2STAGE_MAX_BYTES = 0
TP8_HIER4X2_QUANT_MIN_BYTES = 0
TP8_HIER4X2_QUANT_AUTO_MIN_BYTES = 40 * 1024
TP8_HIER4X2_MAX_BYTES = 640 * 1024
TP8_DMA_MIN_BYTES = 640 * 1024 + 1


def tp8_dma_hier4x2_mode() -> str:
    """Return the normalized ``B12X_PCIE_DMA_HIER4X2`` policy mode.

    Returns one of ``"auto"``, ``"2phase"``, ``"butterfly"``, or ``"off"``.
    Default is ``"auto"``, which activates Dual-Socket Hier4x2 (Butterfly for
    small/medium payloads and 2-Phase 4-Ring + Twin for large prefill payloads)
    on 8-GPU SM89 hosts or whenever ``B12X_PCIE_DMA_TWIN_PAIRS`` is configured.
    """
    raw = os.getenv("B12X_PCIE_DMA_HIER4X2", "").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("0", "off", "false", "no", "ring1d", "flat"):
        return "off"
    if raw in ("1", "on", "true", "yes", "2phase", "ring", "ring4x2", "hier4x2"):
        return "2phase"
    if raw in ("butterfly", "bfly"):
        return "butterfly"
    raise ValueError(
        "B12X_PCIE_DMA_HIER4X2 must be auto, 1/on/2phase, butterfly, or 0/off; "
        f"got {raw!r}"
    )


def tp8_hier4x2_2stage_max_bytes() -> int:
    """Return the byte threshold for 2-stage vs 3-stage Hier-4+4 sentinel AllReduce.

    Set ``B12X_PCIE_HIER4X2_2STAGE_MAX_BYTES=0`` to force pure 3-stage RSAG, or
    a larger byte cap (e.g. ``40960`` for 4 rows @ H=5120 BF16) to extend 2-stage.
    """
    raw = os.getenv("B12X_PCIE_HIER4X2_2STAGE_MAX_BYTES", "").strip()
    if not raw:
        return TP8_HIER4X2_2STAGE_MAX_BYTES
    value = int(raw)
    if value < 0:
        raise ValueError(
            f"B12X_PCIE_HIER4X2_2STAGE_MAX_BYTES must be non-negative, got {value}"
        )
    return value


def tp8_hier4x2_quant_min_bytes() -> int:
    """Return the minimum payload bytes for INT7 wire-compressed Hier-4+4 sentinel AR.

    Returns 0 when disabled (lossless BF16 wire). Controlled by
    ``B12X_ONESHOT_HIER4X2_QUANT``:
      - ``0`` / ``off`` / ``false`` / ``bf16``: disabled (0)
      - ``1`` / ``on`` / ``true`` / ``i7`` / ``i8``: all 16-elem aligned sizes (16)
      - ``auto``: 40 KiB (T >= 4 @ H=5120)
      - positive integer bytes: custom threshold
    """
    raw = os.getenv("B12X_ONESHOT_HIER4X2_QUANT", "").strip().lower()
    if not raw:
        return TP8_HIER4X2_QUANT_MIN_BYTES
    if raw in ("0", "off", "false", "no", "bf16"):
        return 0
    if raw in ("1", "on", "true", "yes", "i7", "int7", "i8", "int8"):
        return 16
    if raw == "auto":
        return TP8_HIER4X2_QUANT_AUTO_MIN_BYTES
    value = int(raw)
    if value < 0:
        raise ValueError(
            f"B12X_ONESHOT_HIER4X2_QUANT must be non-negative, got {raw!r}"
        )
    return value


def tp4_bf16_transport(
    nbytes: int, *, payload_ready: bool, twoshot_available: bool
) -> str:
    """Choose among transports whose storage and alias contracts are satisfied."""
    if payload_ready:
        if nbytes <= TP4_ONESHOT_MAX_BYTES:
            return "remote_push_full"
        if twoshot_available and nbytes > TP4_RSAG_MAX_BYTES:
            return "twoshot"
        return "remote_push_rsag"
    if twoshot_available and nbytes >= BF16_TWOSHOT_MIN_BYTES:
        return "twoshot"
    return "pull"


def tp8_bf16_transport(
    nbytes: int,
    *,
    payload_ready: bool,
    twoshot_available: bool = False,
    dma_available: bool = False,
) -> str:
    """Choose the SM89 2-socket (4+4) TP8 BF16 transport from measured crossovers.

    Multi-CTA ``twoshot`` (``TwoShotBf16Launch``) hits the 16.4x multi-target
    BAR1 write-combining cliff on 2-socket EPYC PCIe hosts (1,250-1,793 us/call
    vs 127 us for 1-CTA ``hier4x2_sentinel_rsag``) and is never selected by
    policy on SM89 TP8.
    """
    del twoshot_available
    if dma_available and nbytes >= TP8_DMA_MIN_BYTES:
        return "dma"
    if payload_ready:
        return "hier4x2_sentinel_rsag"
    return "pull"
