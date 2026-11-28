"""CPU unit tests for Wave 8B SM89 W4A8 MoE optimizations.

Covers:
  - Wave 8B environment variable parsing & validation.
  - Persistent prefill CTA cap math (``sm89_prefill_persistent_ctas``).
  - Stream-K partition / O(1) inverse bijection and collision-free ``2 * P``
    buffer slot proof across decode group counts and SM grids.
  - ``_Sm89CsfPlane`` byte offsets vs ``BlockStorageLayout`` and bit-exact
    CPU simulation of destination-3 1-bit MXFP4 inline CSF decoding
    (including tail ``nc in {1,2,3,4}`` and ``> 32`` exception loops).
  - ``sm89_w4a8_scratch_nbytes`` monotonicity and exact arena accounting
    matching ``launch_sm89_w4a8_moe`` across Stream-K, fused reduce, and V3.
  - Kernel instantiation and AD102 SMEM occupancy budgets (V3 FC1/FC2 2 CTAs/SM,
    V2 FC1/FC2 3 CTAs/SM).
  - SM89 ``_tuning.py`` inline-CSF & V3 tile defaults (without affecting SM120).
"""

from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
import pytest

from b12x._lib.quant.csf_blocks import BlockStorageLayout
from b12x.loader._csf_blocks import (
    _from_logical_components,
    block_order,
    codes_in_native_order,
    group_block_offsets,
)
from b12x.moe._shared.kernels import w4a8_sm89


# ---------------------------------------------------------------------------
# 1. Environment variable parsing & persistent CTA caps
# ---------------------------------------------------------------------------


def test_wave8b_boolean_env_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = (
        (w4a8_sm89.SM89_MOE_CSF_INLINE_ENV, w4a8_sm89.sm89_csf_inline_enabled, True),
        (w4a8_sm89.SM89_DECODE_STREAMK_ENV, w4a8_sm89.sm89_decode_streamk_enabled, False),
        (
            w4a8_sm89.SM89_DECODE_FUSED_REDUCE_ENV,
            w4a8_sm89.sm89_decode_fused_reduce_enabled,
            True,
        ),
    )
    for env_name, fn, default_val in cases:
        monkeypatch.delenv(env_name, raising=False)
        assert fn() is default_val
        for raw, expected in (
            ("1", True),
            ("true", True),
            ("yes", True),
            ("on", True),
            ("auto", default_val),
            ("", default_val),
            ("0", False),
            ("false", False),
            ("no", False),
            ("off", False),
        ):
            monkeypatch.setenv(env_name, raw)
            assert fn() is expected
        monkeypatch.setenv(env_name, "bogus")
        with pytest.raises(ValueError, match=env_name):
            fn()


def test_wave8b_numeric_and_v3_env_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(w4a8_sm89.SM89_DECODE_STREAMK_CTAS_PER_SM_ENV, raising=False)
    assert w4a8_sm89.sm89_decode_streamk_ctas_per_sm() == 2
    for val in (1, 2, 3, 4):
        monkeypatch.setenv(w4a8_sm89.SM89_DECODE_STREAMK_CTAS_PER_SM_ENV, str(val))
        assert w4a8_sm89.sm89_decode_streamk_ctas_per_sm() == val
    monkeypatch.setenv(w4a8_sm89.SM89_DECODE_STREAMK_CTAS_PER_SM_ENV, "5")
    with pytest.raises(ValueError, match="CTAS_PER_SM"):
        w4a8_sm89.sm89_decode_streamk_ctas_per_sm()

    monkeypatch.delenv(w4a8_sm89.SM89_PREFILL_RESERVE_SMS_ENV, raising=False)
    assert w4a8_sm89.sm89_prefill_reserve_sms() == 0
    monkeypatch.setenv(w4a8_sm89.SM89_PREFILL_RESERVE_SMS_ENV, "8")
    assert w4a8_sm89.sm89_prefill_reserve_sms() == 8
    monkeypatch.setenv(w4a8_sm89.SM89_PREFILL_RESERVE_SMS_ENV, "12")
    assert w4a8_sm89.sm89_prefill_reserve_sms() == 12
    monkeypatch.setenv(w4a8_sm89.SM89_PREFILL_RESERVE_SMS_ENV, "-1")
    with pytest.raises(ValueError, match="RESERVE_SMS"):
        w4a8_sm89.sm89_prefill_reserve_sms()

    monkeypatch.delenv(w4a8_sm89.SM89_PREFILL_V3_ENV, raising=False)
    assert w4a8_sm89.sm89_prefill_v3_enabled(512) is False
    assert w4a8_sm89.sm89_prefill_v3_enabled(1536) is False
    assert w4a8_sm89.sm89_prefill_v3_enabled(4096) is False
    assert w4a8_sm89.sm89_prefill_v3_enabled(None) is False
    monkeypatch.setenv(w4a8_sm89.SM89_PREFILL_V3_ENV, "1")
    assert w4a8_sm89.sm89_prefill_v3_enabled(256) is True
    monkeypatch.setenv(w4a8_sm89.SM89_PREFILL_V3_ENV, "0")
    assert w4a8_sm89.sm89_prefill_v3_enabled(4096) is False
    monkeypatch.setenv(w4a8_sm89.SM89_PREFILL_V3_ENV, "maybe")
    with pytest.raises(ValueError, match="PREFILL_V3"):
        w4a8_sm89.sm89_prefill_v3_enabled(4096)


def test_sm89_prefill_persistent_ctas() -> None:
    # 114-SM AD102 (RTX 4090 D) reserving 8 SMs for aux DMA streams.
    assert w4a8_sm89.sm89_prefill_persistent_ctas(114, 2, 8) == 212
    assert w4a8_sm89.sm89_prefill_persistent_ctas(114, 3, 8) == 318
    # Disabled (reserve_sms == 0) returns 0 (non-persistent).
    assert w4a8_sm89.sm89_prefill_persistent_ctas(114, 2, 0) == 0
    # Tiny device cap never drops below 1 active SM.
    assert w4a8_sm89.sm89_prefill_persistent_ctas(4, 2, 8) == 2


# ---------------------------------------------------------------------------
# 2. Stream-K partition, inverse, and collision-free 2*P buffer slot proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("active_g", [1, 2, 3, 6, 12, 15, 16, 18, 22, 42, 64])
@pytest.mark.parametrize("grid_ctas", [1, 8, 114, 228, 342])
@pytest.mark.parametrize("k_tiles", [1, 3, 40])
def test_streamk_partition_inverse_and_collision_free_buffers(
    active_g: int, grid_ctas: int, k_tiles: int
) -> None:
    blocks_i = 9  # DS4.1 TP8: I=288 -> 9 blocks of 32
    num_pairs = active_g * blocks_i
    total_work = num_pairs * k_tiles
    eff_p = min(grid_ctas, total_work)
    base_w = total_work // eff_p
    rem_w = total_work % eff_p

    # 1. Partition covers [0, total_work) disjointly with <= 1 tile imbalance.
    lengths = []
    covered = 0
    for p in range(eff_p):
        lo, hi = w4a8_sm89._sm89_streamk_partition_bounds(total_work, eff_p, p)
        assert lo == covered
        assert hi > lo
        lengths.append(hi - lo)
        for t in range(lo, hi):
            assert w4a8_sm89._sm89_streamk_cta_of(t, base_w, rem_w) == p
        covered = hi
    assert covered == total_work
    assert max(lengths) - min(lengths) <= 1

    # 2. Simulate exact CTA segment loop and prove:
    #    - Every (pair_id, kt) is computed by exactly one CTA.
    #    - Every split segment uses a unique buffer slot in [0, 2 * grid_ctas).
    #    - Ascending reduction [p_first..p_last] reads exact slots written for pair_id.
    computed = set()
    slot_owner: dict[int, tuple[int, int]] = {}
    pair_contributors: dict[int, list[int]] = {pid: [] for pid in range(num_pairs)}

    for cta_id in range(eff_p):
        t_start, t_end = w4a8_sm89._sm89_streamk_partition_bounds(
            total_work, eff_p, cta_id
        )
        cur_t = t_start
        while cur_t < t_end:
            pair_id = cur_t // k_tiles
            pair_start_t = pair_id * k_tiles
            pair_end_t = pair_start_t + k_tiles
            seg_end_t = min(t_end, pair_end_t)
            k_begin = cur_t - pair_start_t
            seg_tiles = seg_end_t - cur_t
            for kt in range(k_begin, k_begin + seg_tiles):
                key = (pair_id, kt)
                assert key not in computed
                computed.add(key)
            is_full = (k_begin == 0) and (seg_tiles == k_tiles)
            p_first = w4a8_sm89._sm89_streamk_cta_of(pair_start_t, base_w, rem_w)
            p_last = w4a8_sm89._sm89_streamk_cta_of(pair_end_t - 1, base_w, rem_w)
            assert p_first <= cta_id <= p_last
            if is_full:
                assert p_first == p_last == cta_id
            else:
                assert p_first < p_last
                buf_idx = (grid_ctas + cta_id) if cta_id == p_first else cta_id
                assert 0 <= buf_idx < 2 * grid_ctas
                assert buf_idx not in slot_owner, (
                    f"Buffer collision at slot {buf_idx}: {slot_owner[buf_idx]} vs {(pair_id, cta_id)}"
                )
                slot_owner[buf_idx] = (pair_id, cta_id)
                pair_contributors[pair_id].append(cta_id)
            cur_t = seg_end_t

    assert len(computed) == total_work
    # Verify every split pair's reduction loop [p_first..p_last] matches exact written slots.
    for pair_id, contribs in pair_contributors.items():
        if not contribs:
            continue
        p_first = contribs[0]
        p_last = contribs[-1]
        assert contribs == list(range(p_first, p_last + 1))
        for p_cur in range(p_first, p_last + 1):
            b_idx = (grid_ctas + p_cur) if p_cur == p_first else p_cur
            assert slot_owner[b_idx] == (pair_id, p_cur)


# ---------------------------------------------------------------------------
# 3. _Sm89CsfPlane byte layout parity & bit-exact CPU decode simulation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_experts,total_rows,k,group_rows",
    [
        (384, 576, 5120, 288),  # DS4.1 TP8 w13 gated
        (384, 5120, 288, 5120),  # DS4.1 TP8 w2 (tail nc=1: 9 cols = 2*4 + 1)
        (8, 288, 5120, 288),  # Non-gated w13
        (16, 160, 192, 160),  # Tail nc=2 (6 cols = 1*4 + 2) + nr=32 tail row group
        (16, 224, 224, 224),  # Tail nc=3 (7 cols = 1*4 + 3) + nr=96 tail row group
    ],
)
def test_sm89_csf_plane_matches_block_storage_layout(
    num_experts: int, total_rows: int, k: int, group_rows: int
) -> None:
    plane = w4a8_sm89._Sm89CsfPlane(num_experts, total_rows, k, group_rows)
    sections = total_rows // group_rows
    ref = BlockStorageLayout(
        group_rows, k // 32, num_experts * sections, "mxfp4", group_records=True
    )
    assert plane.sections == sections
    assert plane.source_experts == ref.experts
    assert plane.columns == ref.columns
    assert plane.column_groups == ref.column_groups
    assert plane.groups == ref.groups
    assert plane.pages == ref.pages
    assert plane.prefixes == ref.prefixes
    assert plane.code_bytes == ref.code_bytes
    assert plane.bases == ref.bases
    assert plane.codes == ref.codes
    assert plane.page_bases == ref.page_bases
    assert plane.offsets == ref.offsets
    assert plane.source_records == ref.source_records


def _build_dest3_csf_buffer(
    logical_scales: np.ndarray, *, group_rows: int
) -> tuple[np.ndarray, int]:
    """Encode logical uint8 [E, total_rows, cols] into destination-3 1-bit CSF bytes."""
    e, total_rows, cols = logical_scales.shape
    sections = total_rows // group_rows
    planes = []
    for ex in range(e):
        for sec in range(sections):
            sub = logical_scales[ex, sec * group_rows : (sec + 1) * group_rows]
            # Pick row bases as min clamped to 254 (1-bit palette: base, base+1)
            bases = np.minimum(sub.min(axis=1), 254).astype(np.uint8)
            diff = sub.astype(np.int16) - bases[:, None]
            outside = (diff < 0) | (diff > 1)
            positions = np.flatnonzero(outside)
            values = sub.ravel()[positions]
            offsets = np.where(outside, 0, diff).astype(np.uint8)
            planes.append(
                _from_logical_components(bases, offsets, positions, values, "mxfp4")
            )

    layout = BlockStorageLayout(
        group_rows, cols, len(planes), "mxfp4", group_records=True
    )
    record_count = sum(p.exceptions.size for p in planes)
    buf = np.zeros(((layout.source_records + record_count * 3 + 15) // 16) * 16, dtype=np.uint8)
    value_offset = layout.source_records + 2 * record_count
    buf[:8] = np.array([value_offset], dtype="<u8").view(np.uint8)

    cursor = 0
    for idx, p in enumerate(planes):
        order = block_order(p.rows, p.columns)
        groups = group_block_offsets(p.rows, p.columns)
        group_of_block = np.repeat(np.arange(layout.groups), np.diff(groups))
        block_prefix = np.arange(layout.blocks) + group_of_block // 32
        counts = p.offsets[block_prefix + 1].astype(np.int64) - p.offsets[block_prefix]
        record_blocks = np.repeat(order, counts)
        local = p.exceptions & 255
        pos = (
            (record_blocks // layout.column_blocks % 4 * 32 + local // 2) * 4
            + record_blocks % layout.column_blocks % 2 * 2
            + local % 2
        ).astype("<u2")
        nc = np.minimum(4, p.columns - record_blocks % layout.column_blocks // 2 * 4)
        pos = (pos // 4 * nc + pos % 4).astype("<u2")
        vals = (p.exceptions >> 8).astype(np.uint8)
        prefixes = np.concatenate(([0], np.cumsum(counts)))[groups]
        pages = (prefixes[:-1:32] + cursor).astype("<u4")
        offs = np.concatenate(
            [
                prefixes[s : min(s + 32, layout.groups) + 1] - prefixes[s]
                for s in range(0, layout.groups, 32)
            ]
        ).astype("<u2")
        native_codes = codes_in_native_order(p, destination=3)
        for origin, arr in (
            (layout.bases + idx * group_rows, p.bases),
            (layout.codes + idx * layout.code_bytes, native_codes),
            (layout.page_bases + idx * layout.pages * 4, pages),
            (layout.offsets + idx * layout.prefixes * 2, offs),
            (layout.source_records + cursor * 2, pos),
            (value_offset + cursor, vals),
        ):
            buf[origin : origin + arr.nbytes] = arr.view(np.uint8)
        cursor += p.exceptions.size
    return buf, value_offset


def _sim_sm89_csf_decode(
    plane: w4a8_sm89._Sm89CsfPlane,
    buf: np.ndarray,
    source_expert: int,
    row_group: int,
    r_start: int,
    n_rows_decode: int,
    kt: int,
) -> np.ndarray:
    """Bit-exact Python mirror of ``_Sm89CsfPlane.decode_warp_chunk32`` / ``rows16``."""
    value_offset = int(buf[:8].view("<u8")[0])
    nr = min(128, plane.rows - row_group * 128)
    nc = min(4, plane.columns - kt * 4)
    codes_group_addr = (
        plane.codes
        + source_expert * plane.code_bytes
        + row_group * (16 * plane.columns)
        + ((kt * nr) >> 1)
    )
    out = np.zeros((n_rows_decode, 4), dtype=np.uint8)
    for lr in range(n_rows_decode):
        r_in = r_start + lr
        local_row = row_group * 128 + r_in
        base_byte = int(buf[plane.bases + source_expert * plane.rows + local_row])
        if nc == 4:
            code_byte = int(buf[codes_group_addr + (r_in >> 1)])
            nib = (code_byte >> ((r_in & 1) << 2)) & 15
            word = (base_byte * 0x01010101) + ((nib * 0x00204081) & 0x01010101)
        elif nc == 1:
            code_byte = int(buf[codes_group_addr + (r_in >> 3)])
            bit = (code_byte >> (r_in & 7)) & 1
            word = base_byte + bit
        elif nc == 2:
            field = r_in << 1
            code_byte = int(buf[codes_group_addr + (field >> 3)])
            bits2 = (code_byte >> (field & 7)) & 3
            word = (base_byte * 0x00000101) + ((bits2 * 0x00204081) & 0x00000101)
        else:
            field = r_in * 3
            bidx = field >> 3
            sh = field & 7
            raw = int(buf[codes_group_addr + bidx])
            if sh >= 6:
                raw |= int(buf[codes_group_addr + bidx + 1]) << 8
            bits3 = (raw >> sh) & 7
            word = (base_byte * 0x00010101) + ((bits3 * 0x00204081) & 0x00010101)
        for c_i in range(4):
            out[lr, c_i] = (word >> (8 * c_i)) & 0xFF

    grp = row_group * plane.column_groups + kt
    page = grp >> 5
    origin = int(
        buf[
            plane.page_bases + (source_expert * plane.pages + page) * 4 :
            plane.page_bases + (source_expert * plane.pages + page) * 4 + 4
        ].view("<u4")[0]
    )
    off_idx = source_expert * plane.prefixes + (grp + page)
    o_pair = buf[plane.offsets + off_idx * 2 : plane.offsets + (off_idx + 2) * 2].view("<u2")
    first = origin + int(o_pair[0])
    end = origin + int(o_pair[1])
    for entry in range(first, end):
        pos = int(buf[plane.source_records + entry * 2 : plane.source_records + entry * 2 + 2].view("<u2")[0])
        if nc == 4:
            erow, ecol = pos >> 2, pos & 3
        elif nc == 1:
            erow, ecol = pos, 0
        elif nc == 2:
            erow, ecol = pos >> 1, pos & 1
        else:
            erow, ecol = pos // 3, pos % 3
        lr = erow - r_start
        if 0 <= lr < n_rows_decode:
            out[lr, ecol] = int(buf[value_offset + entry])
    return out[:, :nc]


@pytest.mark.parametrize(
    "total_rows,k,group_rows",
    [
        (576, 512, 288),  # Gated, 2 sections, tail row group nr=32, nc=4
        (160, 288, 160),  # Single section, tail nr=32, tail nc=1 (9 cols)
        (224, 192, 224),  # Tail nr=96, tail nc=2 (6 cols)
        (160, 224, 160),  # Tail nr=32, tail nc=3 (7 cols)
    ],
)
def test_sm89_csf_inline_decode_bit_exact_including_over_32_exceptions(
    total_rows: int, k: int, group_rows: int
) -> None:
    rng = np.random.default_rng(12345 + total_rows * 17 + k)
    e = 3
    cols = k // 32
    # Create realistic base + {0,1} scales, then inject 0, 1, 17, and 45 (>32!)
    # exceptions into distinct (expert, row_group, kt) tiles.
    bases = rng.integers(115, 135, size=(e, total_rows, 1), dtype=np.uint8)
    logical = (bases + rng.integers(0, 2, size=(e, total_rows, cols), dtype=np.uint8)).astype(
        np.uint8
    )
    # Inject dense >32 exceptions into expert 0, group (rg=0, kt=0) and tail kt!
    for idx in range(45):
        logical[0, idx, 0] = np.uint8(140 + (idx % 10))
    for idx in range(37):
        logical[1, idx, cols - 1] = np.uint8(142 + (idx % 8))
    # Inject sparse 1 exception into expert 2
    logical[2, 5, 0] = np.uint8(150)

    buf, _ = _build_dest3_csf_buffer(logical, group_rows=group_rows)
    plane = w4a8_sm89._Sm89CsfPlane(e, total_rows, k, group_rows)
    sections = total_rows // group_rows

    for ex in range(e):
        for sec in range(sections):
            src_e = ex * sections + sec
            for rg in range(plane.row_groups):
                nr = min(128, group_rows - rg * 128)
                for kt in range(plane.column_groups):
                    nc = min(4, cols - kt * 4)
                    # Verify both decode_warp_chunk32 (32-row chunks) and decode_warp_rows16 (16-row chunks)
                    for step in (32, 16):
                        for r_start in range(0, nr, step):
                            got = _sim_sm89_csf_decode(
                                plane, buf, src_e, rg, r_start, step, kt
                            )
                            r_abs0 = sec * group_rows + rg * 128 + r_start
                            ref = logical[ex, r_abs0 : r_abs0 + step, kt * 4 : kt * 4 + nc]
                            np.testing.assert_array_equal(got, ref)


# ---------------------------------------------------------------------------
# 4. Scratch sizing monotonicity & exact arena match
# ---------------------------------------------------------------------------


def _simulate_launch_arena_bytes(
    *,
    m: int,
    num_topk: int,
    num_experts: int,
    h: int,
    i: int,
    prefill: bool,
    prefill_v3: bool,
    stream_k: bool,
    streamk_max_ctas: int,
    fc1_ks: int,
    one_tile: bool,
    fused_reduce: bool,
    fc2_blocks_h: int,
    raw_routes: bool,
    deterministic_output: bool,
    prequantized_input: bool,
) -> int:
    off = 0

    def take(nbytes: int) -> None:
        nonlocal off
        off = w4a8_sm89._align_up(off, 16) + nbytes

    routes = m * num_topk
    if not prequantized_input:
        take(m * h)
        take(m * (h // 32))
        take(max(512, ((h // 32 + 3) // 4) * 512))
    take(routes * i)
    take(routes * w4a8_sm89._align_up(i // 32, 4))
    group_m = (
        (128 if prefill_v3 else 64)
        if prefill
        else (8 if one_tile else 16)
    )
    max_g = w4a8_sm89.sm89_max_groups(m, num_topk, num_experts, group_m)
    take(max_g * (3 + group_m) * 4)
    take(16)
    take(routes * 4)
    if not prefill:
        take(routes * h * 4)
        if stream_k:
            per_split = 2048 if one_tile else 4096
            take(2 * streamk_max_ctas * per_split)
            take(max_g * (i // 32) * 4)
        elif fc1_ks > 1:
            per_split = 2048 if one_tile else 4096
            take(max_g * (i // 32) * fc1_ks * per_split)
            take(max_g * (i // 32) * 4)
        if fused_reduce:
            take(max(1, fc2_blocks_h) * 4)
    else:
        take(16)
        if raw_routes:
            pass
        elif deterministic_output:
            take(routes * h * 2)
        else:
            take(m * h * 4)
    return off


@pytest.mark.parametrize("stream_k_env", ["1", "0"])
@pytest.mark.parametrize("fused_env", ["1", "0"])
def test_scratch_sizing_monotonic_and_covers_launch(
    monkeypatch: pytest.MonkeyPatch, stream_k_env: str, fused_env: str
) -> None:
    monkeypatch.setenv(w4a8_sm89.SM89_DECODE_STREAMK_ENV, stream_k_env)
    monkeypatch.setenv(w4a8_sm89.SM89_DECODE_FUSED_REDUCE_ENV, fused_env)
    monkeypatch.delenv(w4a8_sm89.SM89_DECODE_STREAMK_CTAS_PER_SM_ENV, raising=False)
    monkeypatch.delenv(w4a8_sm89.SM89_FC1_KSPLIT_ENV, raising=False)
    monkeypatch.delenv(w4a8_sm89.SM89_PREFILL_THRESHOLD_ENV, raising=False)

    e, h, i, topk, sms = 384, 5120, 288, 6, 114
    decode_ms = [1, 2, 3, 5, 8, 9, 16, 32, 64, 128]
    decode_sizes = [
        w4a8_sm89.sm89_w4a8_scratch_nbytes(
            max_tokens=m,
            num_topk=topk,
            num_experts=e,
            hidden_size=h,
            intermediate_size=i,
            sm_count=sms,
        )
        for m in decode_ms
    ]
    # Monotonic across decode capacities.
    for a, b in zip(decode_sizes, decode_sizes[1:]):
        assert b >= a

    # Shared-capacity decode plan (max_tokens=128) covers all live M <= 128 (including M<=8 one_tile fast path!).
    cap_128 = decode_sizes[-1]
    for m in decode_ms:
        used = _simulate_launch_arena_bytes(
            m=m,
            num_topk=topk,
            num_experts=e,
            h=h,
            i=i,
            prefill=False,
            prefill_v3=False,
            stream_k=(stream_k_env == "1"),
            streamk_max_ctas=sms * 2,
            fc1_ks=w4a8_sm89.sm89_fc1_k_split(m, h),
            one_tile=(m <= 8),
            fused_reduce=(fused_env == "1"),
            fc2_blocks_h=h // 128,
            raw_routes=False,
            deterministic_output=False,
            prequantized_input=False,
        )
        assert used <= cap_128

    # Prefill V1/V2 (group_m=64) and V3 (group_m=128) both fit inside prefill scratch.
    for m in (256, 512, 1536, 2048, 4096):
        for det in (False, True):
            cap = w4a8_sm89.sm89_w4a8_scratch_nbytes(
                max_tokens=m,
                num_topk=topk,
                num_experts=e,
                hidden_size=h,
                intermediate_size=i,
                deterministic_output=det,
                sm_count=sms,
            )
            for v3 in (False, True):
                used = _simulate_launch_arena_bytes(
                    m=m,
                    num_topk=topk,
                    num_experts=e,
                    h=h,
                    i=i,
                    prefill=True,
                    prefill_v3=v3,
                    stream_k=False,
                    streamk_max_ctas=0,
                    fc1_ks=1,
                    one_tile=False,
                    fused_reduce=False,
                    fc2_blocks_h=0,
                    raw_routes=False,
                    deterministic_output=det,
                    prequantized_input=False,
                )
                assert used <= cap


# ---------------------------------------------------------------------------
# 5. Kernel constructors & AD102 SMEM occupancy budgets
# ---------------------------------------------------------------------------


def test_wave8b_kernel_constructors_and_smem_budgets() -> None:
    ad102_smem_per_sm = 100 * 1024  # 100 KiB SM89 opt-in SMEM per SM

    # Prefill V3 FC1: BM=128, exact BN_inter=32 (0% padding on I=288 -> 9 blocks), 2 CTAs/SM
    fc1_v3 = w4a8_sm89._Sm89PrefillFc1V3Kernel(
        hidden=5120,
        intermediate=288,
        topk=6,
        activation="silu",
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        mma="fp8",
        stages=2,
        weight_evict_first=True,
        num_experts=384,
        csf_inline=True,
        persistent_max_ctas=212,
    )
    assert fc1_v3.blocks_i == 9  # 9 * 32 == 288 (0% N-padding!)
    assert fc1_v3.total_smem_bytes == 42768
    aligned_v3_fc1 = math.ceil(fc1_v3.total_smem_bytes / 128) * 128
    assert 2 * aligned_v3_fc1 <= ad102_smem_per_sm  # 2 CTAs/SM

    # Prefill V3 FC2: BM=128, BN=128, BK=64, stages=3, 2 CTAs/SM
    fc2_v3 = w4a8_sm89._Sm89PrefillFc2V3Kernel(
        hidden=5120,
        intermediate=288,
        topk=6,
        mma="fp8",
        scatter_mode="atomic_f32",
        stages=3,
        weight_evict_first=True,
        num_experts=384,
        csf_inline=True,
        persistent_max_ctas=212,
    )
    assert fc2_v3.blocks_h == 40
    assert fc2_v3.total_smem_bytes == 38928
    aligned_v3_fc2 = math.ceil(fc2_v3.total_smem_bytes / 128) * 128
    assert 2 * aligned_v3_fc2 <= ad102_smem_per_sm  # 2 CTAs/SM

    # Prefill V2 FC1 with inline CSF stays <= 33,792 B (3 CTAs/SM!)
    fc1_v2 = w4a8_sm89._Sm89PrefillFc1V2Kernel(
        hidden=5120,
        intermediate=288,
        topk=6,
        activation="silu",
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        mma="fp8",
        stages=2,
        weight_evict_first=True,
        num_experts=384,
        csf_inline=True,
        persistent_max_ctas=318,
    )
    assert fc1_v2.total_smem_bytes == 33792
    assert 3 * fc1_v2.total_smem_bytes <= ad102_smem_per_sm

    # Prefill V2 FC2 with inline CSF + persistent stays 3 CTAs/SM
    fc2_v2 = w4a8_sm89._Sm89PrefillFc2V2Kernel(
        hidden=5120,
        intermediate=288,
        topk=6,
        mma="fp8",
        scatter_mode="atomic_f32",
        stages=3,
        weight_evict_first=True,
        num_experts=384,
        csf_inline=True,
        persistent_max_ctas=318,
    )
    assert fc2_v2.total_smem_bytes == 25872
    aligned_v2_fc2 = math.ceil(fc2_v2.total_smem_bytes / 128) * 128
    assert 3 * aligned_v2_fc2 <= ad102_smem_per_sm

    # Decode FC1 Stream-K + inline CSF and Decode FC2 fused reduce + inline CSF
    dec_fc1 = w4a8_sm89._Sm89DecodeFc1Kernel(
        hidden=5120,
        intermediate=288,
        topk=6,
        activation="silu",
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        mma="fp8",
        one_tile=True,
        num_experts=384,
        csf_inline=True,
        weight_evict_first=True,
        stream_k=True,
        stream_k_max_ctas=228,
    )
    assert dec_fc1.stream_k is True
    assert dec_fc1.stream_k_max_ctas == 228
    assert dec_fc1.csf is not None

    dec_fc2 = w4a8_sm89._Sm89DecodeFc2Kernel(
        hidden=5120,
        intermediate=288,
        mma="fp8",
        one_tile=True,
        num_experts=384,
        topk=6,
        csf_inline=True,
        weight_evict_first=True,
        fused_reduce=True,
        output_dtype="bfloat16",
    )
    assert dec_fc2.fused_reduce is True
    assert dec_fc2.blocks_h == 40
    assert dec_fc2.csf is not None


# ---------------------------------------------------------------------------
# 6. _tuning.py SM89 inline-CSF & V3 selection (SM120 unchanged)
# ---------------------------------------------------------------------------


def test_sm89_tuning_inline_csf_and_v3_tile_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe.fused_moe._tuning import (
        TUNING,
        MoeDecodeConfig,
        MoeDecodeQuery,
        validate_moe_decode_config,
    )
    from b12x.preparation.types import DeviceIdentity, FrozenMapping

    sm89 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 9),
        sm_count=114,
        product_name="NVIDIA GeForce RTX 4090 D",
    )
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=188,
        product_name="NVIDIA RTX PRO 6000 Blackwell",
    )

    def make_query(num_tokens: int, csf_inline: bool = True) -> MoeDecodeQuery:
        return MoeDecodeQuery(
            quant_mode="w4a8_mx",
            quant_modes=("w4a8_mx",),
            source_format="fp4_e8m0_k32",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=384,
            hidden_size=5120,
            intermediate_size=288,
            top_k=6,
            num_tokens=num_tokens,
            routed_rows=num_tokens * 6,
            route_num_experts=384,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=False,
            output_layout="token",
            split_fc1_scales=False,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="w13",
            weight_layouts=("qmma_repacked",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            w4a16_block_size_m=None,
            fast_math=True,
            numerical_recipe=None,
            controls=FrozenMapping(),
            shared_input_scales=False,
            csf_inline_scales=csf_inline,
            a4_prefill=None,
            autotune_effort="default",
            prequantized_input=False,
        )

    monkeypatch.delenv(w4a8_sm89.SM89_MOE_CSF_INLINE_ENV, raising=False)
    monkeypatch.delenv(w4a8_sm89.SM89_PREFILL_V3_ENV, raising=False)

    # Decode M=8 -> tile_m=32, csf_inline_scales=True
    q_dec = make_query(8, csf_inline=True)
    cfg_dec = TUNING.default_config(q_dec, sm89)
    assert cfg_dec.dynamic_tile_m == 32
    assert cfg_dec.csf_inline_scales is True
    validate_moe_decode_config(q_dec, cfg_dec, sm89)

    # Mid-prefill M=512 -> tile_m=64 (V1), csf_inline_scales=True
    q_mid = make_query(512, csf_inline=True)
    cfg_mid = TUNING.default_config(q_mid, sm89)
    assert cfg_mid.dynamic_tile_m == 64
    assert cfg_mid.csf_inline_scales is True
    validate_moe_decode_config(q_mid, cfg_mid, sm89)

    # Large prefill M=4096 -> tile_m=128 (V3), csf_inline_scales=True
    q_pre = make_query(4096, csf_inline=True)
    cfg_pre = TUNING.default_config(q_pre, sm89)
    assert cfg_pre.dynamic_tile_m == 128
    assert cfg_pre.csf_inline_scales is True
    validate_moe_decode_config(q_pre, cfg_pre, sm89)

    # Disabling B12X_SM89_MOE_CSF_INLINE=0 disables inline CSF cleanly
    monkeypatch.setenv(w4a8_sm89.SM89_MOE_CSF_INLINE_ENV, "0")
    assert TUNING.default_config(q_dec, sm89).csf_inline_scales is False
    assert TUNING.default_config(q_pre, sm89).csf_inline_scales is False

    # SM120 still rejects wide dynamic_tile_m=128 inline override
    with pytest.raises(ValueError, match="prepared compressed planes"):
        validate_moe_decode_config(
            q_pre,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=128,
                dynamic_route_mode="grouped",
                csf_inline_scales=True,
            ),
            sm120,
        )
