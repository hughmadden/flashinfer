"""Host-only launch geometry shared by W4A16 planning and execution.

This module intentionally imports no CuTe/CUTLASS DSL dependencies so host
tuning, validation and sizing queries remain usable without compiling kernels.
"""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS


# The W4A16 launch model chooses blocks/SM from static resource usage
# for each specialization. Most entries are measured from the local SM121 JIT
# output; conservative caps keep supported intermediate route tiles launchable
# when their exact count cannot change the resulting occupancy.
_W4A16_REGS_SM121 = {
    (256, 1, 8, 8, True): 118,
    (256, 1, 16, 4, True): 118,
    (256, 1, 16, 8, True): 118,
    (256, 1, 32, 2, True): 118,
    (128, 1, 4, 8, True): 118,
    (128, 1, 8, 4, True): 120,
    # K32 FC2 tile of intermediate sizes 32 mod 64 (2048/TP6 = 352): one warp
    # row of four 64-column warps, the per-warp work of the N64/K128 tile.
    (128, 1, 16, 2, True): 128,
    (256, 1, 8, 8, False): 158,
    # The wide-N single-route tile is already above the one-CTA/SM register
    # threshold in the narrower N=128 schedule. The architectural cap keeps
    # the same launch contract until this specialization is measured directly.
    (256, 1, 16, 4, False): 255,
    (128, 1, 4, 8, False): 154,
    (128, 1, 8, 4, False): 143,
    (128, 1, 16, 2, False): 160,
    (128, 2, 16, 2, False): 220,
    (128, 3, 16, 2, False): 255,
    (128, 4, 16, 2, False): 255,
    (256, 2, 16, 4, False): 212,
    (128, 2, 4, 8, False): 215,
    (128, 2, 8, 4, False): 214,
    # Measured from the spill-free mixed-Trellis block-32 prefill kernel.
    # FC2 keeps the paired-M8 schedule qualified by mixed_trellis.py.
    (256, 2, 8, 8, False): 175,
    (256, 3, 16, 4, False): 249,
    # Block-48 is already above the one-CTA/SM register threshold at block-32.
    # Use the architectural cap until it has its own measured resource entry;
    # both values produce the same one-CTA/SM launch contract.
    (256, 3, 8, 8, False): 255,
    (128, 3, 4, 8, False): 249,
    (128, 3, 8, 4, False): 250,
    (256, 4, 16, 4, False): 255,
    # Measured by the mixed-Trellis block-64 qualification gate. This is the
    # stock one-grid prefill tile geometry (N=128, K=128) with four 16-row
    # route blocks per CTA. Keeping the measured entry permits block-64
    # routing without changing the K3/K4 accumulation geometry.
    (256, 4, 8, 8, False): 255,
    (128, 4, 4, 8, False): 255,
    (128, 4, 8, 4, False): 255,
}


def _w4a16_num_regs(
    *,
    cta_threads: int,
    cta_m_blocks: int,
    cta_n_blocks: int,
    cta_k_blocks: int,
    uses_m_block_8: bool,
    weight_layout: str = "packed",
) -> int:
    key = (
        int(cta_threads),
        int(cta_m_blocks),
        int(cta_n_blocks),
        int(cta_k_blocks),
        bool(uses_m_block_8),
    )
    if weight_layout in BLOCK_CODECS:
        if uses_m_block_8 and (
            cta_threads == 256 or (cta_n_blocks == 4 and cta_k_blocks == 8)
        ):
            return 128
        return 255
    try:
        return _W4A16_REGS_SM121[key]
    except KeyError as exc:
        raise ValueError(
            f"missing W4A16 register count for NVFP4 BF16 specialization {key}"
        ) from exc


def _reduction_shared_bytes(tile_n: int, tile_k: int, uses_m_block_8: bool) -> int:
    """Extent of the FP32 stores in the CTA partial reduction.

    M8 uses four vec4 stores with a two-vector stride; larger M uses eight
    contiguous vec4 stores. The K128 first pass also uses a second row eight
    strides away. This is larger than the dense BF16 output tile and may
    extend into the dead activation staging region.
    It must never overlap a codec LUT appended after the GEMM's shared region.
    """
    reduction_rows = int(tile_k) // 64
    if reduction_rows == 0:
        return 0
    vectors = (7 if uses_m_block_8 else 8) + (8 if reduction_rows == 2 else 0)
    return (int(tile_n) // 2) * vectors * 16


def packed_gemm_scratch_elements(
    *,
    size_n: int,
    route_slots: int,
    moe_block_size: int,
    sms: int,
    weight_layout: str = "packed",
) -> int:
    scratch_n = int(size_n)
    if weight_layout == "modelopt":
        # Native partials include masked columns; M8 also admits the N512 FC2 tile.
        max_tile_n = 512 if int(moe_block_size) == 8 else 256
        scratch_n = ((scratch_n + max_tile_n - 1) // max_tile_n) * max_tile_n
    elements = min(
        scratch_n * int(route_slots),
        int(sms) * 4 * int(moe_block_size) * 256,
    )
    if moe_block_size == 8:
        elements *= 2
        if weight_layout in BLOCK_CODECS:
            # Parallel split-K retains one M8 partial per resident CTA.
            elements = max(elements, int(sms) * 2 * 8 * 256)
    return max(elements, 1)


def w4a16_workspace_elements(
    sms: int,
    *,
    max_blocks_per_sm: int = 4,
    min_elements: int = 0,
) -> int:
    """Lock/workspace int32 elements; covers one lock per resident CTA."""
    return max(int(sms) * int(max_blocks_per_sm) + 2, int(min_elements))


def _trellis256_dense_launch_geometry(
    *,
    size_m: int,
    size_k: int,
    size_n: int,
    sms: int,
) -> tuple[int, tuple[int, int]]:
    """Avoid short spill waves in the persistent dense-Trellis schedule.

    A default M64/N256 launch can leave only a handful of CTAs in a second or
    third SM wave. Narrow projections benefit from a smaller M tile, while wide
    projections already expose enough N parallelism and only need N128 for a
    two-wave spill. Past three waves the smaller tile's scheduler overhead costs
    more than the remaining imbalance.
    """
    default = (64, (64, 256 if size_n % 256 == 0 else 128))
    if size_n % 256 != 0 or sms <= 0:
        return default
    tasks = ((int(size_m) + 63) // 64) * (int(size_n) // 256)
    waves = (tasks + int(sms) - 1) // int(sms)
    if waves not in (2, 3):
        return default
    spill = tasks - (waves - 1) * int(sms)
    if spill > max(16, int(sms) // 10):
        return default
    n_tiles_256 = int(size_n) // 256
    if n_tiles_256 <= 32:
        return (48, (64, 128 if waves == 2 else 256))
    if waves == 2:
        return (64, (64, 128))
    if int(size_k) <= 4096:
        return (48, (64, 256))
    return default


def trellis256_dense_streamk_grid_x(
    *,
    route_blocks: int,
    n_tiles: int,
    k_tiles: int,
    grid_cap: int,
    schedule_whole_tiles: bool,
    moe_block_size: int,
    tile_n: int,
    trellis_pair_kind: str | None,
    lock_capacity: int,
    c_tmp_elements: int,
) -> int:
    """Select the dense Trellis grid, splitting K across the full SM grid.

    Stream-K is only enabled for unpaird native Trellis on small-M schedules
    compiled with ``schedule_whole_tiles=False`` and ``moe_block_size >= 16``
    (so ``uses_m_block_8`` is false and the small-M split-K branch is never
    taken). When the natural ``route_blocks * n_tiles`` grid underfills the
    device, the grid expands over K work units up to the resident-CTA cap.

    The kernel indexes both lock slots and c_tmp scratch slots by the local
    mn-tile index in the split-K tail, which is bounded by
    ``global_mn_tiles = route_blocks * n_tiles``. The capacity checks below
    guarantee every such index is in bounds before enabling the expansion;
    otherwise the historical grid is preserved.
    """
    route_blocks = int(route_blocks)
    n_tiles = int(n_tiles)
    k_tiles = int(k_tiles)
    grid_cap = int(grid_cap)
    if route_blocks <= 0 or n_tiles <= 0 or k_tiles <= 0 or grid_cap <= 0:
        raise ValueError("Trellis Stream-K geometry requires positive dimensions")
    global_mn_tiles = max(route_blocks * n_tiles, 1)
    grid_x = min(grid_cap, global_mn_tiles)
    if (
        trellis_pair_kind is not None
        or bool(schedule_whole_tiles)
        or int(moe_block_size) < 16
        or global_mn_tiles >= grid_cap
    ):
        return grid_x
    block_rows = ((int(moe_block_size) + 15) // 16) * 16
    required_scratch = global_mn_tiles * block_rows * int(tile_n)
    if (
        int(lock_capacity) < global_mn_tiles
        or int(c_tmp_elements) < required_scratch
    ):
        return grid_x
    stream_grid = min(
        grid_cap,
        int(lock_capacity),
        max(global_mn_tiles * k_tiles, 1),
    )
    return max(grid_x, stream_grid)


__all__ = [
    "_W4A16_REGS_SM121",
    "_reduction_shared_bytes",
    "_trellis256_dense_launch_geometry",
    "_w4a16_num_regs",
    "packed_gemm_scratch_elements",
    "trellis256_dense_streamk_grid_x",
    "w4a16_workspace_elements",
]
