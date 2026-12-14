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


# SM89 TP8 uses the ordinary pull epoch and full peer barrier, including
# trimmed calls. 4+4 rounds socket partials even without a wire codec and its
# pacing barrier is unqualified. Keep its dormant source out of live plans.
SM89_TP8_PULL = (
    ("transport", "pull"),
    ("codec", "none"),
    ("quant_min_packs", 0),
    ("two_stage_max_packs", 0),
    ("synchronization", "peer_barrier"),
)
TP8_HIER4X2_2STAGE_MAX_BYTES = 0
TP8_HIER4X2_QUANT_MIN_BYTES = 0
TP8_HIER4X2_QUANT_AUTO_MIN_BYTES = 40 * 1024
TP8_DMA_MIN_BYTES = 640 * 1024 + 1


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
    """Keep an explicitly available precision DMA path, otherwise use pull."""
    del payload_ready, twoshot_available
    if dma_available and nbytes >= TP8_DMA_MIN_BYTES:
        return "dma"
    return "pull"


def validate_oneshot_policy(query, device=None) -> None:
    """Fail closed on stale declarations, including untuned fixed plans."""
    call, setup = query.call, query.setup
    if "hier4x2_sentinel_rsag" in (
        call.get("transport"),
        call.get("eager_transport"),
    ) or any(
        key.startswith(("hier4x2_", "sm89_w11b", "sm89_w13c"))
        for key in (*setup, *call)
    ):
        raise ValueError("unqualified PCIe 4+4 transport or policy")
    policy = setup.get("sm89_tp8_policy")
    if policy is None and not (
        query.world_size == 8 and getattr(device, "compute_capability", None) == (8, 9)
    ):
        return
    if query.world_size != 8 or policy != SM89_TP8_PULL:
        raise ValueError("missing or invalid SM89 TP8 pull policy")
    if query.surface.endswith(".all_reduce"):
        if call.get("transport") != "pull" or call.get("eager_transport") != "pull":
            raise ValueError("SM89 TP8 requires precise pull for eager and graph calls")
    elif call.get("mode") != ("stage_pull" if call["stage_input"] else "registered"):
        raise ValueError("SM89 TP8 requires precise pull for fused calls")


def validate_sm89_tp8_overrides() -> None:
    """Reject unsupported protocols during coordinated pre-allocation setup."""
    for name in (
        "B12X_PCIE_SM89_ALLOW_TWOSHOT",
        "B12X_PCIE_ONESHOT_W11B",
        "B12X_SM89_W13C_ONESHOT",
        "B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES",
        "B12X_PCIE_HIER4X2_FP32_QUANT_MIN_BYTES",
        "B12X_PCIE_HIER4X2_2STAGE_MAX_BYTES",
        "B12X_PCIE_TP8_OWNER_REDUCE",
        "B12X_PCIE_ONESHOT_PUSH",
    ):
        if os.getenv(name, "").strip().lower() not in ("", "0", "off", "false", "no"):
            raise ValueError(f"{name} is unsupported on SM89 TP8; use precise pull")
    if tp8_hier4x2_quant_min_bytes():
        raise ValueError("B12X_ONESHOT_HIER4X2_QUANT is unsupported on SM89 TP8")
    for name in (
        "B12X_PCIE_HIER4X2_BLOCKS",
        "B12X_PCIE_HIER4X2_THREADS",
        "B12X_PCIE_HIER4X2_SYNC_MIN_BYTES",
        "B12X_SM89_W13C_I7_SYNC_MIN_BYTES",
        "B12X_PCIE_TP8_FUSED_BLOCKS",
        "B12X_PCIE_FUSED_THREADS",
        "B12X_PCIE_FUSED_CTAS_PER_ROW",
    ):
        if os.getenv(name, "").strip():
            raise ValueError(f"{name} is unsupported on SM89 TP8; use precise pull")
