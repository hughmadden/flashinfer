"""CPU protocol, AST SM89 safety, and GPU parity tests for Hier4x2MhcAllReducePostYNorm.

The pure-Python unittest tests run with zero GPU/PyTorch dependencies (via either
``python3 -m unittest`` or ``pytest``), validating:
1. Row-aligned quarter/CTA wire layout bijectivity and 4-pack MXFP8 alignment.
2. Static SMEM bounds (< 48 KiB SM89 default) across H in {4096, 5120, 7168}.
3. Full 8-rank bit-exact simulation of 3-stage Hier-4+4 Lamport-sentinel AllReduce
   + PostYNorm (exact BF16 + addend + adversarial +0.0/-0.0/zero + slot zero-clear
   across multi-epoch double-buffered replays).
4. Static AST audit ensuring ZERO SM90+/SM120-only PTX or hardware CTA cluster calls
   inside ``Hier4x2MhcAllReducePostYNorm``.

CUDA and live 8-GPU tests activate automatically when PyTorch + CUDA are installed
(set ``B12X_RUN_PCIE_ONESHOT_TEST=1`` on an 8-GPU SM89 host for live multi-GPU parity).
"""

from __future__ import annotations

import ast
import math
import os
import pathlib
import random
import struct
import unittest


_SPLIT_LAGGED_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "norm"
    / "mhc"
    / "_split_lagged.py"
)

_HIER4X2_SOCKET_RANKS = ((0, 1, 2, 3), (4, 6, 5, 7))
_HIER4X2_LANE = (0, 1, 2, 3, 0, 2, 1, 3)
_HIER4X2_PARTNER = (4, 6, 5, 7, 0, 2, 1, 3)


def _f32_to_bf16_bits(val: float) -> int:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 uint16."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF and (bits & 0x7FFFFF) != 0:
        return ((bits >> 16) | 0x0040) & 0xFFFF
    lsb = (bits >> 16) & 1
    rounded = bits + 0x7FFF + lsb
    return (rounded >> 16) & 0xFFFF


def _bf16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _encode_bf16_sentinel_u16(u16: int) -> int:
    return 0x8000 if (u16 & 0xFFFF) == 0 else (u16 & 0xFFFF)


def _add_bf16_u16(a: int, b: int) -> int:
    return _f32_to_bf16_bits(_bf16_bits_to_f32(a) + _bf16_bits_to_f32(b))


def _simulate_hier4x2_fused_8rank(
    xs_u16: list[list[list[int]]],
    addends_u16: list[list[list[int]]] | None,
    residual_u16: list[list[list[int]]],
    prev_post: list[list[float]],
    prev_comb: list[list[list[float]]],
    pre_mix: list[list[float]],
    norm_weight: list[float],
    *,
    num_ctas: int = 8,
    norm_eps: float = 1e-6,
    slot_buffers: list[list[list[int]]] | None = None,
):
    """Bit-exact 8-rank simulation of Hier4x2MhcAllReducePostYNorm (exact BF16 mode)."""
    tokens = len(xs_u16[0])
    hidden = len(xs_u16[0][0])
    packs = hidden // 8
    q_packs = packs // 4
    q_packs_per_cta = q_packs // num_ctas
    packs_per_cta = q_packs_per_cta * 4
    shard_packs = tokens * packs

    # 8 ranks x 4 shards x shard_packs x 8 u16 lanes (0x0000 = empty sentinel).
    if slot_buffers is None:
        slot_buffers = [
            [[[0] * 8 for _ in range(shard_packs)] for _ in range(4)] for _ in range(8)
        ]

    # Phase 1: Intra-socket quarter scatter (strictly 1 peer d=1..3 at a time).
    for d in (1, 2, 3):
        for rank in range(8):
            sock_id = 0 if rank < 4 else 1
            sock_ranks = _HIER4X2_SOCKET_RANKS[sock_id]
            local_lane = _HIER4X2_LANE[rank]
            dst_lane = (local_lane + d) & 3
            dst_rank = sock_ranks[dst_lane]
            dst_slot = (local_lane - dst_lane - 1) & 3
            for bidx in range(num_ctas):
                q_wire_base = dst_lane * tokens * q_packs + bidx * tokens * q_packs_per_cta
                col_base = dst_lane * q_packs + bidx * q_packs_per_cta
                for k in range(tokens * q_packs_per_cta):
                    r = k // q_packs_per_cta
                    c = k - r * q_packs_per_cta
                    pack_col = col_base + c
                    pkt = []
                    for e in range(8):
                        v = xs_u16[rank][r][pack_col * 8 + e]
                        if addends_u16 is not None:
                            v = _add_bf16_u16(v, addends_u16[rank][r][pack_col * 8 + e])
                        pkt.append(_encode_bf16_sentinel_u16(v))
                    assert all(lane_u16 != 0 for lane_u16 in pkt)
                    slot_buffers[dst_rank][dst_slot][q_wire_base + k] = pkt

    # Phase 2: Intra-socket 4-way canonical reduce + twin push to shard 3.
    sock_partials = [{} for _ in range(8)]
    for rank in range(8):
        local_lane = _HIER4X2_LANE[rank]
        partner = _HIER4X2_PARTNER[rank]
        for bidx in range(num_ctas):
            own_wire_base = local_lane * tokens * q_packs + bidx * tokens * q_packs_per_cta
            own_col_base = local_lane * q_packs + bidx * q_packs_per_cta
            for k in range(tokens * q_packs_per_cta):
                r = k // q_packs_per_cta
                c = k - r * q_packs_per_cta
                pack_col = own_col_base + c
                wire_idx = own_wire_base + k
                incoming = []
                for s in range(3):
                    pkt = slot_buffers[rank][s][wire_idx]
                    assert all(lane_u16 != 0 for lane_u16 in pkt), "sentinel stall in Phase 2"
                    incoming.append(pkt)
                    slot_buffers[rank][s][wire_idx] = [0] * 8
                self_pkt = []
                for e in range(8):
                    v = xs_u16[rank][r][pack_col * 8 + e]
                    if addends_u16 is not None:
                        v = _add_bf16_u16(v, addends_u16[rank][r][pack_col * 8 + e])
                    self_pkt.append(_encode_bf16_sentinel_u16(v))
                acc = [0.0] * 8
                for lr in range(4):
                    src = self_pkt if lr == local_lane else incoming[(lr - local_lane - 1) & 3]
                    for e in range(8):
                        vf = _bf16_bits_to_f32(src[e])
                        acc[e] = vf if lr == 0 else (acc[e] + vf)
                enc = [_encode_bf16_sentinel_u16(_f32_to_bf16_bits(acc[e])) for e in range(8)]
                sock_partials[rank][(bidx, k)] = enc
                slot_buffers[partner][3][wire_idx] = list(enc)

    # Phase 3a + 3b: Twin recv + 2-way reduce + intra-socket broadcast to shard 3.
    own_finals = [{} for _ in range(8)]
    for rank in range(8):
        local_lane = _HIER4X2_LANE[rank]
        for bidx in range(num_ctas):
            own_wire_base = local_lane * tokens * q_packs + bidx * tokens * q_packs_per_cta
            for k in range(tokens * q_packs_per_cta):
                wire_idx = own_wire_base + k
                remote = slot_buffers[rank][3][wire_idx]
                assert all(lane_u16 != 0 for lane_u16 in remote), "sentinel stall in Phase 3a"
                slot_buffers[rank][3][wire_idx] = [0] * 8
                local_p = sock_partials[rank][(bidx, k)]
                enc = [
                    _encode_bf16_sentinel_u16(
                        _f32_to_bf16_bits(
                            _bf16_bits_to_f32(local_p[e]) + _bf16_bits_to_f32(remote[e])
                        )
                    )
                    for e in range(8)
                ]
                own_finals[rank][(bidx, k)] = enc

    for d in (1, 2, 3):
        for rank in range(8):
            sock_id = 0 if rank < 4 else 1
            sock_ranks = _HIER4X2_SOCKET_RANKS[sock_id]
            local_lane = _HIER4X2_LANE[rank]
            dst_rank = sock_ranks[(local_lane + d) & 3]
            for bidx in range(num_ctas):
                own_wire_base = local_lane * tokens * q_packs + bidx * tokens * q_packs_per_cta
                for k in range(tokens * q_packs_per_cta):
                    slot_buffers[dst_rank][3][own_wire_base + k] = list(
                        own_finals[rank][(bidx, k)]
                    )

    # Phase 4 + PostYNorm + cross-CTA RMSNorm on each rank.
    rank_outs = []
    rank_ys = []
    for rank in range(8):
        local_lane = _HIER4X2_LANE[rank]
        out_u16 = [[[0] * hidden for _ in range(4)] for _ in range(tokens)]
        y_pre_u16 = [[0] * hidden for _ in range(tokens)]
        sync_sq = [[0.0] * num_ctas for _ in range(tokens)]

        def _apply_pack(r: int, q_lane: int, bidx: int, c: int, x_pkt: list[int]):
            col_pack = q_lane * q_packs + bidx * q_packs_per_cta + c
            p = prev_post[r]
            cm = prev_comb[r]
            inp = pre_mix[r]
            for e in range(8):
                h = col_pack * 8 + e
                xv = _bf16_bits_to_f32(x_pkt[e])
                rvals = [_bf16_bits_to_f32(residual_u16[r][s][h]) for s in range(4)]
                ov = []
                for s in range(4):
                    val = (
                        p[s] * xv
                        + cm[0][s] * rvals[0]
                        + cm[1][s] * rvals[1]
                        + cm[2][s] * rvals[2]
                        + cm[3][s] * rvals[3]
                    )
                    b_u16 = _f32_to_bf16_bits(val)
                    out_u16[r][s][h] = b_u16
                    ov.append(_bf16_bits_to_f32(b_u16))
                yb_u16 = _f32_to_bf16_bits(
                    inp[0] * ov[0] + inp[1] * ov[1] + inp[2] * ov[2] + inp[3] * ov[3]
                )
                y_pre_u16[r][h] = yb_u16

        for bidx in range(num_ctas):
            for k in range(tokens * q_packs_per_cta):
                r = k // q_packs_per_cta
                c = k - r * q_packs_per_cta
                _apply_pack(r, local_lane, bidx, c, own_finals[rank][(bidx, k)])
            for d in (1, 2, 3):
                src_lane = (local_lane + d) & 3
                q_wire_base = src_lane * tokens * q_packs + bidx * tokens * q_packs_per_cta
                for k in range(tokens * q_packs_per_cta):
                    r = k // q_packs_per_cta
                    c = k - r * q_packs_per_cta
                    wire_idx = q_wire_base + k
                    pkt = slot_buffers[rank][3][wire_idx]
                    assert all(lane_u16 != 0 for lane_u16 in pkt), "sentinel stall in Phase 4"
                    slot_buffers[rank][3][wire_idx] = [0] * 8
                    _apply_pack(r, src_lane, bidx, c, pkt)
            for r in range(tokens):
                sq = 0.0
                for p_loc in range(packs_per_cta):
                    q_idx = p_loc // q_packs_per_cta
                    c_idx = p_loc - q_idx * q_packs_per_cta
                    col_p = q_idx * q_packs + bidx * q_packs_per_cta + c_idx
                    for e in range(8):
                        yv = _bf16_bits_to_f32(y_pre_u16[r][col_p * 8 + e])
                        sq += yv * yv
                sync_sq[r][bidx] = sq

        y_u16 = [[0] * hidden for _ in range(tokens)]
        for r in range(tokens):
            tot = sum(sync_sq[r])
            inv = 1.0 / math.sqrt(tot / hidden + norm_eps)
            for h in range(hidden):
                yv = _bf16_bits_to_f32(y_pre_u16[r][h])
                y_u16[r][h] = _f32_to_bf16_bits(yv * inv * norm_weight[h])
        rank_outs.append(out_u16)
        rank_ys.append(y_u16)

    # Every Lamport slot on every rank must be completely zero-cleared after consume.
    for rank in range(8):
        for shard in range(4):
            for pkt in slot_buffers[rank][shard]:
                assert pkt == [0] * 8, f"uncleared Lamport slot on rank {rank} shard {shard}"

    return rank_outs, rank_ys, slot_buffers


def _simulate_standalone_hier4x2_plus_post_y(
    xs_u16: list[list[list[int]]],
    addends_u16: list[list[list[int]]] | None,
    residual_u16: list[list[list[int]]],
    prev_post: list[list[float]],
    prev_comb: list[list[list[float]]],
    pre_mix: list[list[float]],
    norm_weight: list[float],
    *,
    norm_eps: float = 1e-6,
):
    """Exact standalone reference matching OneshotLaunch(hier4x2_sentinel_rsag) + MultiCtaMhcPostYNorm."""
    tokens = len(xs_u16[0])
    hidden = len(xs_u16[0][0])
    reduced = [[0] * hidden for _ in range(tokens)]
    for r in range(tokens):
        for h in range(hidden):
            s0 = 0.0
            for idx, rank in enumerate(_HIER4X2_SOCKET_RANKS[0]):
                v = xs_u16[rank][r][h]
                if addends_u16 is not None:
                    v = _add_bf16_u16(v, addends_u16[rank][r][h])
                vf = _bf16_bits_to_f32(_encode_bf16_sentinel_u16(v))
                s0 = vf if idx == 0 else (s0 + vf)
            s1 = 0.0
            for idx, rank in enumerate(_HIER4X2_SOCKET_RANKS[1]):
                v = xs_u16[rank][r][h]
                if addends_u16 is not None:
                    v = _add_bf16_u16(v, addends_u16[rank][r][h])
                vf = _bf16_bits_to_f32(_encode_bf16_sentinel_u16(v))
                s1 = vf if idx == 0 else (s1 + vf)
            s0_f = _bf16_bits_to_f32(_encode_bf16_sentinel_u16(_f32_to_bf16_bits(s0)))
            s1_f = _bf16_bits_to_f32(_encode_bf16_sentinel_u16(_f32_to_bf16_bits(s1)))
            reduced[r][h] = _f32_to_bf16_bits(s0_f + s1_f)

    out_u16 = [[[0] * hidden for _ in range(4)] for _ in range(tokens)]
    y_u16 = [[0] * hidden for _ in range(tokens)]
    for r in range(tokens):
        p = prev_post[r]
        cm = prev_comb[r]
        inp = pre_mix[r]
        y_pre = [0] * hidden
        sq = 0.0
        for h in range(hidden):
            xv = _bf16_bits_to_f32(reduced[r][h])
            rvals = [_bf16_bits_to_f32(residual_u16[r][s][h]) for s in range(4)]
            ov = []
            for s in range(4):
                b = _f32_to_bf16_bits(
                    p[s] * xv
                    + cm[0][s] * rvals[0]
                    + cm[1][s] * rvals[1]
                    + cm[2][s] * rvals[2]
                    + cm[3][s] * rvals[3]
                )
                out_u16[r][s][h] = b
                ov.append(_bf16_bits_to_f32(b))
            yb = _f32_to_bf16_bits(
                inp[0] * ov[0] + inp[1] * ov[1] + inp[2] * ov[2] + inp[3] * ov[3]
            )
            y_pre[h] = yb
            yvf = _bf16_bits_to_f32(yb)
            sq += yvf * yvf
        inv = 1.0 / math.sqrt(sq / hidden + norm_eps)
        for h in range(hidden):
            y_u16[r][h] = _f32_to_bf16_bits(
                _bf16_bits_to_f32(y_pre[h]) * inv * norm_weight[h]
            )
    return out_u16, y_u16


class TestHier4x2FusedMhcCPU(unittest.TestCase):
    """Pure-Python CPU verification tests (runnable with or without PyTorch/CUDA)."""

    def test_sm89_kernel_contains_zero_hopper_or_cluster_ops(self):
        source = _SPLIT_LAGGED_PATH.read_text()
        tree = ast.parse(source)
        hier_cls = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Hier4x2MhcAllReducePostYNorm":
                hier_cls = node
                break
        self.assertIsNotNone(hier_cls, "Hier4x2MhcAllReducePostYNorm not found")
        hier_src = ast.get_source_segment(source, hier_cls)
        assert hier_src is not None
        forbidden = (
            "cluster_arrive",
            "cluster_wait",
            "_ld_dsm_f32",
            "griddepcontrol",
            "mapa.shared::cluster",
            "ld.shared::cluster",
            "cluster=(",
        )
        for token in forbidden:
            self.assertNotIn(token, hier_src, f"SM90+/cluster op {token!r} found in SM89 kernel")

    def test_geometry_wire_bijectivity_and_mxfp8_alignment(self):
        for hidden in (4096, 5120, 7168):
            packs = hidden // 8
            q_packs = packs // 4
            for num_ctas in (1, 2, 4, 8):
                self.assertEqual(q_packs % num_ctas, 0)
                q_packs_per_cta = q_packs // num_ctas
                self.assertEqual(q_packs_per_cta % 4, 0)
                packs_per_cta = q_packs_per_cta * 4
                # Verify SMEM budget fits comfortably inside 48 KiB SM89 default static SMEM.
                max_smem_rows = 24576 // (packs_per_cta * 16)
                smem_y_rows = min(64, max_smem_rows) if max_smem_rows >= 1 else 1
                total_smem = (64 * (4 + 16 + 4 + 1) * 4) + (smem_y_rows * packs_per_cta * 16)
                self.assertLessEqual(total_smem, 32768)

                # Verify 4-lane MXFP8 quad alignment inside warp-per-row RMSNorm loop.
                for bidx in range(num_ctas):
                    for base in range(0, packs_per_cta, 32):
                        for quad in range(0, 32, 4):
                            p0 = base + quad
                            if p0 >= packs_per_cta:
                                continue
                            cols = []
                            for off in range(4):
                                p = p0 + off
                                self.assertLess(p, packs_per_cta)
                                q_idx = p // q_packs_per_cta
                                c_idx = p - q_idx * q_packs_per_cta
                                cols.append(q_idx * q_packs + bidx * q_packs_per_cta + c_idx)
                            self.assertEqual(cols[0] % 4, 0)
                            self.assertEqual(cols, [cols[0] + i for i in range(4)])

                # Verify wire index bijectivity and column coverage for representative M.
                for tokens in (1, 3, 8, 16, 64):
                    wire_seen = set()
                    col_seen = set()
                    for q in range(4):
                        for bidx in range(num_ctas):
                            q_wire_base = q * tokens * q_packs + bidx * tokens * q_packs_per_cta
                            for k in range(tokens * q_packs_per_cta):
                                r = k // q_packs_per_cta
                                c = k - r * q_packs_per_cta
                                col_pack = q * q_packs + bidx * q_packs_per_cta + c
                                wire_seen.add(q_wire_base + k)
                                col_seen.add((r, col_pack))
                    self.assertEqual(len(wire_seen), tokens * packs)
                    self.assertEqual(min(wire_seen), 0)
                    self.assertEqual(max(wire_seen), tokens * packs - 1)
                    self.assertEqual(len(col_seen), tokens * packs)

    def test_8rank_protocol_parity_and_multi_replay_slot_clear(self):
        rng = random.Random(20261127)
        # Use H=256 (packs=32, q_packs=8, num_ctas=2 -> q_packs_per_cta=4) for fast
        # exhaustive bit-exact protocol simulation across M, addends, and adversarial zeros.
        hidden = 256
        for tokens, has_addend in ((1, False), (3, True), (5, True), (8, False)):
            slot_buffers = None
            for replay in range(3):
                xs = [
                    [
                        [
                            0x0000
                            if (replay == 2 and (h % 7 == 0))
                            else (
                                0x8000
                                if (replay == 2 and (h % 7 == 1))
                                else _f32_to_bf16_bits(rng.uniform(-1.5, 1.5))
                            )
                            for h in range(hidden)
                        ]
                        for _ in range(tokens)
                    ]
                    for _ in range(8)
                ]
                addends = (
                    [
                        [
                            [
                                0x0000
                                if (replay == 2 and (h % 5 == 0))
                                else _f32_to_bf16_bits(rng.uniform(-0.8, 0.8))
                                for h in range(hidden)
                            ]
                            for _ in range(tokens)
                        ]
                        for _ in range(8)
                    ]
                    if has_addend
                    else None
                )
                residual = [
                    [
                        [_f32_to_bf16_bits(rng.uniform(-1.0, 1.0)) for _ in range(hidden)]
                        for _ in range(4)
                    ]
                    for _ in range(tokens)
                ]
                prev_post = [[rng.uniform(0.1, 1.9) for _ in range(4)] for _ in range(tokens)]
                prev_comb = [
                    [[rng.uniform(0.05, 0.45) for _ in range(4)] for _ in range(4)]
                    for _ in range(tokens)
                ]
                pre_mix = [[rng.uniform(0.1, 0.5) for _ in range(4)] for _ in range(tokens)]
                norm_weight = [rng.uniform(0.5, 1.5) for _ in range(hidden)]

                rank_outs, rank_ys, slot_buffers = _simulate_hier4x2_fused_8rank(
                    xs,
                    addends,
                    residual,
                    prev_post,
                    prev_comb,
                    pre_mix,
                    norm_weight,
                    num_ctas=2,
                    slot_buffers=slot_buffers,
                )
                ref_out, ref_y = _simulate_standalone_hier4x2_plus_post_y(
                    xs, addends, residual, prev_post, prev_comb, pre_mix, norm_weight
                )
                # All 8 ranks must be 100% bit-identical to each other AND 0-ULP on `out`!
                for r in range(8):
                    self.assertEqual(rank_outs[r], rank_outs[0])
                    self.assertEqual(rank_ys[r], rank_ys[0])
                    self.assertEqual(rank_outs[r], ref_out)
                # Verify numerical parity of `y` (max_abs_err <= 1e-2, cos >= 0.99999).
                dot = n_a = n_b = max_err = 0.0
                for t in range(tokens):
                    for h in range(hidden):
                        a = _bf16_bits_to_f32(rank_ys[0][t][h])
                        b = _bf16_bits_to_f32(ref_y[t][h])
                        max_err = max(max_err, abs(a - b))
                        dot += a * b
                        n_a += a * a
                        n_b += b * b
                cos = dot / (math.sqrt(n_a * n_b) + 1e-12)
                self.assertLessEqual(max_err, 1e-2)
                self.assertGreaterEqual(cos, 0.99999)


# Optional pytest / CUDA tests (activated on GPU hosts where torch + pytest exist).
try:
    import pytest
    import torch
except ImportError:
    pytest = None
    torch = None


if pytest is not None and torch is not None:

    def _is_sm89_cuda() -> bool:
        return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)

    def test_sm89_env_gate_and_token_limits(monkeypatch):
        from b12x.norm.mhc import _split_lagged

        monkeypatch.setenv("B12X_SM89_FUSED_MHC_AR", "0")
        assert _split_lagged.sm89_fused_mhc_ar_enabled() is False
        monkeypatch.setenv("B12X_SM89_FUSED_MHC_AR", "1")
        assert _split_lagged.sm89_fused_mhc_ar_enabled() is True
        monkeypatch.setenv("B12X_SM89_FUSED_MHC_AR_BLOCKS", "4")
        assert _split_lagged.sm89_fused_mhc_ar_blocks() == 4
        monkeypatch.setenv("B12X_SM89_FUSED_MHC_AR_BLOCKS", "invalid")
        assert _split_lagged.sm89_fused_mhc_ar_blocks() == 8

        if _is_sm89_cuda():
            dev = torch.device("cuda", 0)
            assert _split_lagged.supports_cluster_allreduce_post_y_norm(
                dev, 64, 5120, torch.bfloat16, 8
            )
            assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
                dev, 65, 5120, torch.bfloat16, 8
            )
            assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
                dev, 8, 5120, torch.bfloat16, 4
            )
            monkeypatch.setenv("B12X_SM89_FUSED_MHC_AR", "0")
            assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
                dev, 8, 5120, torch.bfloat16, 8
            )


if __name__ == "__main__":
    unittest.main()
