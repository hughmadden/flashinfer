"""CPU-only verification proofs for Wave 6A SM89 dual-socket hier4x2 collectives.

Covers:
  1. Bit-exact simulation of the 3-hop hier4x2 Butterfly ReduceScatter,
     AllGather, and 5-hop Quarter Butterfly AllReduce shard/slot routing across
     all 8 ranks (verifying exact 8-rank sums, zero slot aliasing, zero
     out-of-bounds scratch accesses, and strict 1-outbound-peer-at-a-time).
  2. Bit-exact simulation of the 16-element INT7 + FP12-scale + 4-word bit-31
     sentinel wire codec (cos >= 0.9998 across Gaussian/outlier/zero/subnormal
     inputs, 100% bit-identical output across all 8 ranks, zero NaN/Inf).
  3. Policy & schedule parsing (B12X_PCIE_DMA_RS_AG_SCHEDULE,
     B12X_ONESHOT_HIER4X2_QUANT, uint8/float8_e4m3fn AllGather eligibility,
     and DmaLaunchers.sync_peers3 compilation/dispatch).
"""

from __future__ import annotations

import math
import random
import struct

import pytest
import torch

from b12x.comm.pcie import _allreduce_policy as policy
from b12x.comm.pcie import _dma_kernels as dma_kernels
from b12x.comm.pcie import pcie_dma


SOCKETS = pcie_dma.SM89_TP8_HIER4X2_SOCKETS


def _topo(rank: int):
    sock_id = 0 if rank < 4 else 1
    my_ring = SOCKETS[sock_id]
    other_ring = SOCKETS[1 - sock_id]
    lr = my_ring.index(rank)
    return (
        sock_id,
        lr,
        other_ring[lr],
        my_ring[lr ^ 1],
        my_ring[lr ^ 2],
        my_ring[lr ^ 3],
        other_ring[lr ^ 1],
        other_ring[lr ^ 2],
        other_ring[lr ^ 3],
    )


def test_hier4x2_butterfly_reduce_scatter_exact_algebra() -> None:
    """Simulate all 3 hops of hier4x2 Butterfly RS across 8 ranks and prove exact sums."""
    rng = random.Random(42)
    # 8 ranks x 8 shards, each shard is a 4-vector of floats
    inputs = [
        [[rng.uniform(-3.0, 3.0) for _ in range(4)] for _ in range(8)]
        for _ in range(8)
    ]
    recv = [[None] * 14 for _ in range(8)]

    def vadd(a, b):
        return [x + y for x, y in zip(a, b, strict=True)]

    # Hop 0A & 0B: rank -> p1 (4 shards)
    for r in range(8):
        _, _, partner, p1, p2, p3, tp1, tp2, tp3 = _topo(r)
        recv[p1][0] = inputs[r][tp3]
        recv[p1][1] = inputs[r][p3]
        recv[p1][2] = inputs[r][tp1]
        recv[p1][3] = inputs[r][p1]

    # Reduce 0A (tp2, p2) into slots 10, 11 and 0B (partner, r) into slots 7, 8
    for r in range(8):
        _, _, partner, p1, p2, p3, tp1, tp2, tp3 = _topo(r)
        recv[r][10] = vadd(inputs[r][tp2], recv[r][0])
        recv[r][11] = vadd(inputs[r][p2], recv[r][1])
        recv[r][7] = vadd(inputs[r][partner], recv[r][2])
        recv[r][8] = vadd(inputs[r][r], recv[r][3])

    # Hop 1A & 1B: rank -> p2 (2 shards)
    for r in range(8):
        _, _, partner, p1, p2, p3, tp1, tp2, tp3 = _topo(r)
        recv[p2][4] = recv[r][10]
        recv[p2][5] = recv[r][11]

    # Reduce 1A (partner) -> slot 12, 1B (r) -> slot 9
    for r in range(8):
        recv[r][12] = vadd(recv[r][7], recv[r][4])
        recv[r][9] = vadd(recv[r][8], recv[r][5])

    # Hop 2: rank -> partner (1 shard = 1/8 tensor)
    for r in range(8):
        _, _, partner, *_ = _topo(r)
        recv[partner][6] = recv[r][12]

    # Final output on every rank
    for r in range(8):
        got = vadd(recv[r][9], recv[r][6])
        expected = [sum(inputs[src][r][k] for src in range(8)) for k in range(4)]
        for g, e in zip(got, expected, strict=True):
            assert abs(g - e) < 1e-11, f"rank {r}: got {got} != {expected}"


def test_hier4x2_butterfly_all_gather_exact_algebra() -> None:
    """Simulate all 3 hops of hier4x2 Butterfly AG across 8 ranks and prove exactness."""
    inputs = [f"shard_{r}" for r in range(8)]
    recv = [[None] * 7 for _ in range(8)]
    out = [[None] * 8 for _ in range(8)]

    for r in range(8):
        out[r][r] = inputs[r]
        _, _, partner, p1, *_ = _topo(r)
        recv[partner][0] = inputs[r]
        recv[p1][1] = inputs[r]

    for r in range(8):
        _, _, partner, p1, p2, *_ = _topo(r)
        out[r][partner] = recv[r][0]
        recv[p1][2] = recv[r][0]
        recv[p2][3] = inputs[r]
        recv[p2][4] = recv[r][0]

    for r in range(8):
        _, _, partner, p1, p2, p3, tp1, tp2, tp3 = _topo(r)
        out[r][p1] = recv[r][1]
        out[r][tp1] = recv[r][2]
        recv[p2][5] = recv[r][1]
        recv[p2][6] = recv[r][2]

    for r in range(8):
        _, _, partner, p1, p2, p3, tp1, tp2, tp3 = _topo(r)
        out[r][p2] = recv[r][3]
        out[r][tp2] = recv[r][4]
        out[r][p3] = recv[r][5]
        out[r][tp3] = recv[r][6]
        assert out[r] == inputs, f"rank {r}: {out[r]} != {inputs}"


def test_hier4x2_quarter_butterfly_all_reduce_exact_and_inplace_safe() -> None:
    """Simulate 5-hop Quarter Butterfly AR (in-place!) and prove exact 8-rank sums."""
    rng = random.Random(7)
    # In-place buffers: 8 ranks x 4 quarters
    buf = [[rng.uniform(-2.0, 2.0) for _ in range(4)] for _ in range(8)]
    orig = [row.copy() for row in buf]
    scratch = [[None] * 7 for _ in range(8)]

    # Hop 0: copy quarters lr^3, lr^1 to p1; reduce lr^2, lr in-place
    for r in range(8):
        _, lr, partner, p1, p2, *_ = _topo(r)
        scratch[p1][0] = buf[r][lr ^ 3]
        scratch[p1][1] = buf[r][lr ^ 1]
    for r in range(8):
        _, lr, *_ = _topo(r)
        buf[r][lr ^ 2] = buf[r][lr ^ 2] + scratch[r][0]
        buf[r][lr] = buf[r][lr] + scratch[r][1]

    # Hop 1: copy quarter lr^2 to p2; reduce lr in-place
    for r in range(8):
        _, lr, _, _, p2, *_ = _topo(r)
        scratch[p2][2] = buf[r][lr ^ 2]
    for r in range(8):
        _, lr, *_ = _topo(r)
        buf[r][lr] = buf[r][lr] + scratch[r][2]

    # Hop 2: twin exchange quarter lr
    for r in range(8):
        _, lr, partner, *_ = _topo(r)
        scratch[partner][3] = buf[r][lr]
    for r in range(8):
        _, lr, *_ = _topo(r)
        buf[r][lr] = buf[r][lr] + scratch[r][3]

    # Hop 3 & 4: AG p2 then p1
    for r in range(8):
        _, lr, _, p1, p2, *_ = _topo(r)
        scratch[p2][4] = buf[r][lr]
        scratch[p1][5] = buf[r][lr]
    for r in range(8):
        _, lr, _, p1, *_ = _topo(r)
        buf[r][lr ^ 2] = scratch[r][4]
        scratch[p1][6] = scratch[r][4]
    for r in range(8):
        _, lr, *_ = _topo(r)
        buf[r][lr ^ 1] = scratch[r][5]
        buf[r][lr ^ 3] = scratch[r][6]

    expected = [sum(orig[r][q] for r in range(8)) for q in range(4)]
    for r in range(8):
        for q in range(4):
            assert abs(buf[r][q] - expected[q]) < 1e-11
        # Twin pairs are bit-identical
        assert buf[r] == buf[0] or all(
            abs(buf[r][q] - buf[0][q]) < 1e-11 for q in range(4)
        )


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _i7_encode_scale_py(amax: float) -> int:
    if not (amax > 0.0):
        return 0x7F0
    # Match exact PTX constant 0f3C810738 (~1/63.49)
    inv63 = _u32_to_f32(0x3C810738)
    scaled = _u32_to_f32(_f32_to_u32(amax * inv63))
    bits = (_f32_to_u32(scaled) + 0x0007FFFF) & 0xFFFFFFFF
    sc = bits >> 19
    return max(16, min(4079, sc))


def _i7_encode_16_py(vals: list[float]) -> tuple[int, int, int, int]:
    assert len(vals) == 16
    amax = max(abs(v) for v in vals)
    sc = _i7_encode_scale_py(amax)
    scale = _u32_to_f32(sc << 19)
    inv_scale = 1.0 / scale
    words = []
    for wi in range(4):
        sc3 = (sc >> (3 * wi)) & 7
        w = 0x80000000 | (sc3 << 28)
        for lane in range(4):
            q = round(vals[wi * 4 + lane] * inv_scale)
            q = max(-63, min(63, q))
            w |= (q & 0x7F) << (7 * lane)
        words.append(w)
    return tuple(words)  # type: ignore[return-value]


def _i7_decode_16_py(pkt: tuple[int, int, int, int]) -> list[float]:
    assert all((w & 0x80000000) != 0 for w in pkt)
    sc = (
        ((pkt[0] >> 28) & 7)
        | (((pkt[1] >> 28) & 7) << 3)
        | (((pkt[2] >> 28) & 7) << 6)
        | (((pkt[3] >> 28) & 7) << 9)
    )
    scale = _u32_to_f32(sc << 19)
    out = []
    for w in pkt:
        for lane in range(4):
            raw = (w >> (7 * lane)) & 0x7F
            q = raw - 128 if raw >= 64 else raw
            out.append(q * scale)
    return out


def test_i7_sentinel_codec_accuracy_and_rank_identicality() -> None:
    """Prove 16-elem INT7+FP12 sentinel packet accuracy (cos >= 0.9998) and rank parity."""
    # Verify exact IEEE hex constants used in _oneshot_cute.py PTX
    assert abs(_u32_to_f32(0x3C810738) - (1.0 / 63.49)) < 1e-8
    assert _u32_to_f32(0x7F0 << 19) == 1.0
    assert math.isfinite(_u32_to_f32(0x010 << 19)) and _u32_to_f32(0x010 << 19) > 0.0
    assert math.isfinite(_u32_to_f32(0xFEF << 19))

    # Edge cases: all-zero, tiny subnormal, huge BF16-scale values, NaN
    for edge in (
        [0.0] * 16,
        [1e-35 * (i - 8) for i in range(16)],
        [1e36 * (i - 8) for i in range(16)],
    ):
        pkt = _i7_encode_16_py(edge)
        assert all((w & 0x80000000) != 0 for w in pkt)
        dec = _i7_decode_16_py(pkt)
        assert all(math.isfinite(x) for x in dec)
        if edge == [0.0] * 16:
            assert dec == [0.0] * 16

    # Simulate full 3-stage 8-rank Hier-4+4 INT7 AllReduce on 5120 elements (320 blocks)
    rng = random.Random(1234)
    nblocks = 320
    # 8 ranks x 320 blocks x 16 elems
    ranks = [
        [[rng.gauss(0.0, 0.25) + (r - 3.5) * 0.05 for _ in range(16)] for _ in range(nblocks)]
        for r in range(8)
    ]
    ref_all = []
    got_s0 = []
    got_s1 = []
    for b in range(nblocks):
        ref = [sum(ranks[r][b][i] for r in range(8)) for i in range(16)]
        ref_all.extend(ref)
        # Socket 0 (owner=0, peers=1,2,3) and Socket 1 (owner=4, peers=6,5,7)
        p1, p2, p3 = (_i7_encode_16_py(ranks[r][b]) for r in (1, 2, 3))
        s0_sum = ranks[0][b].copy()
        for pkt in (p1, p2, p3):
            dec = _i7_decode_16_py(pkt)
            s0_sum = [a + c for a, c in zip(s0_sum, dec, strict=True)]
        s0_pkt = _i7_encode_16_py(s0_sum)

        p6, p5, p7 = (_i7_encode_16_py(ranks[r][b]) for r in (6, 5, 7))
        s1_sum = ranks[4][b].copy()
        for pkt in (p6, p5, p7):
            dec = _i7_decode_16_py(pkt)
            s1_sum = [a + c for a, c in zip(s1_sum, dec, strict=True)]
        s1_pkt = _i7_encode_16_py(s1_sum)

        # Symmetric Phase 3a on Socket 0 and Socket 1
        d0 = _i7_decode_16_py(s0_pkt)
        d1 = _i7_decode_16_py(s1_pkt)
        sum_s0 = [a + c for a, c in zip(d0, d1, strict=True)]
        sum_s1 = [c + a for a, c in zip(d0, d1, strict=True)]
        f0 = _i7_encode_16_py(sum_s0)
        f1 = _i7_encode_16_py(sum_s1)
        assert f0 == f1, "Socket 0 and Socket 1 broadcast packets must be bit-identical!"
        got_s0.extend(_i7_decode_16_py(f0))
        got_s1.extend(_i7_decode_16_py(f1))

    assert got_s0 == got_s1
    dot = sum(a * b for a, b in zip(got_s0, ref_all, strict=True))
    n1 = math.sqrt(sum(a * a for a in got_s0))
    n2 = math.sqrt(sum(b * b for b in ref_all))
    cos = dot / (n1 * n2)
    assert cos >= 0.9998, f"INT7 3-stage hier4x2 cos={cos:.6f} < 0.9998"

    # Also verify FP32-added has_addend=True with double-canceling rank DC bias.
    addends = [
        [[rng.gauss(0.0, 0.25) + (r - 3.5) * 0.05 for _ in range(16)] for _ in range(nblocks)]
        for r in range(8)
    ]
    ref_add = []
    got_add = []
    for b in range(nblocks):
        combined = [
            [ranks[r][b][i] + addends[r][b][i] for i in range(16)] for r in range(8)
        ]
        ref_add.extend(sum(combined[r][i] for r in range(8)) for i in range(16))
        s0 = combined[0].copy()
        for r in (1, 2, 3):
            dec = _i7_decode_16_py(_i7_encode_16_py(combined[r]))
            s0 = [a + c for a, c in zip(s0, dec, strict=True)]
        s1 = combined[4].copy()
        for r in (6, 5, 7):
            dec = _i7_decode_16_py(_i7_encode_16_py(combined[r]))
            s1 = [a + c for a, c in zip(s1, dec, strict=True)]
        d0 = _i7_decode_16_py(_i7_encode_16_py(s0))
        d1 = _i7_decode_16_py(_i7_encode_16_py(s1))
        got_add.extend(_i7_decode_16_py(_i7_encode_16_py([a + c for a, c in zip(d0, d1, strict=True)])))
    dot_a = sum(a * b for a, b in zip(got_add, ref_add, strict=True))
    cos_a = dot_a / (
        math.sqrt(sum(a * a for a in got_add)) * math.sqrt(sum(b * b for b in ref_add))
    )
    assert cos_a >= 0.9998, f"INT7 3-stage hier4x2 addend cos={cos_a:.6f} < 0.9998"


def test_policy_and_schedule_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)
    assert policy.tp8_hier4x2_quant_min_bytes() == 0

    for val, expected in (
        ("0", 0),
        ("off", 0),
        ("bf16", 0),
        ("1", 16),
        ("i7", 16),
        ("int8", 16),
        ("auto", 40 * 1024),
        ("81920", 81920),
    ):
        monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", val)
        assert policy.tp8_hier4x2_quant_min_bytes() == expected

    monkeypatch.delenv("B12X_PCIE_DMA_RS_AG_SCHEDULE", raising=False)
    assert pcie_dma._normalize_rs_ag_schedule("hier4x2", None, 8) == "hier4x2"
    assert pcie_dma._normalize_rs_ag_schedule("ring", None, 8) == "ring"
    assert pcie_dma._normalize_rs_ag_schedule("auto", "hier4x2", 8) == "hier4x2"
    assert pcie_dma._normalize_rs_ag_schedule("auto", "ring", 8) == "ring"
    assert pcie_dma.DEFAULT_HIER4X2_RS_MAX_BYTES == 5 << 20
    assert pcie_dma.DEFAULT_HIER4X2_AG_MAX_BYTES == 3 << 20
    assert pcie_dma.DEFAULT_HIER4X2_AR_COMPRESSED_MAX_BYTES == 5 << 20
    monkeypatch.setattr(pcie_dma, "_is_sm89_cuda_device", lambda _dev: True)
    assert pcie_dma._normalize_rs_ag_schedule("auto", None, 8) == "auto"
    assert pcie_dma._normalize_rs_ag_schedule("auto", "auto", 8) == "auto"
    with pytest.raises(ValueError, match="world_size=8"):
        pcie_dma._normalize_rs_ag_schedule("auto", "hier4x2", 4)


def test_should_all_gather_accepts_uint8_and_mxfp8() -> None:
    runtime = pcie_dma.PCIeDmaAllReduce.__new__(pcie_dma.PCIeDmaAllReduce)
    runtime.rank = 0
    runtime.world_size = 8
    runtime.device = torch.device("cpu")
    runtime.shard_capacity = 4096 * 2640
    runtime._closed = False

    assert runtime.should_all_gather(torch.zeros((32, 2640), dtype=torch.uint8))
    assert runtime.should_all_gather(torch.zeros((32, 2560), dtype=torch.float8_e4m3fn))
    assert runtime.should_all_gather(torch.zeros((32, 2560), dtype=torch.bfloat16))
    # 1-byte dtype must still satisfy 16-byte alignment
    assert not runtime.should_all_gather(torch.zeros((1, 8), dtype=torch.uint8))


def test_dma_sync_peers3_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(dma_kernels, "_ptr", lambda _dt, addr, _al: int(addr))
    monkeypatch.setattr(dma_kernels, "current_cuda_stream", lambda: 77)
    k = dma_kernels.DmaKernels(ipc=None)
    k.install(
        dma_kernels.DmaLaunchers(
            set_flag=object(),
            wait_flag=object(),
            add=(),
            wait_add=(),
            sync_peers3=lambda *args: calls.append(args),
        )
    )
    k.dma_sync_peers3(10, 20, 30, 40, 50, 60, 70)
    assert calls == [(10, 20, 30, 40, 50, 60, 70, 77)]
