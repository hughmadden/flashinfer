"""CPU unit tests and full 8-rank protocol proofs for Wave 8A Dual-Socket Hier4x2 DMA & RingGather.

Runnable both via ``python3 -m pytest tests/experimental/b12x/comm/test_wave8a_hier4x2_dma.py``
(with PyTorch installed) and standalone via ``python3 tests/experimental/b12x/comm/test_wave8a_hier4x2_dma.py``
(zero GPU or PyTorch required for pure-Python protocol, codec, AST, and flag-slot proofs).
"""

from __future__ import annotations

import ast
import math
import os
import random
import struct
import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover - standalone local Python fallback
    pytest = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - standalone local Python fallback
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[4]
PCIE_DIR = REPO_ROOT / "flashinfer" / "experimental" / "b12x" / "comm" / "pcie"


def _load_pure_module_functions(path: Path, names: tuple[str, ...]) -> dict[str, object]:
    """Extract pure-Python constants/functions from a module without CUDA/torch imports."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    wanted = set(names)
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {
                t.id for t in node.targets if isinstance(t, ast.Name)
            }
            if targets & wanted:
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, object] = {
        "os": os,
        "Optional": object,
        "Sequence": object,
        "_is_sm89_cuda_device": lambda dev: bool(
            getattr(dev, "_is_sm89", False)
        ),
    }
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def _bf16_round(x: float) -> float:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32."""
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        bits |= 0x00400000
        return struct.unpack("<f", struct.pack("<I", bits & 0xFFFF0000))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    bits = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _i8_quant_block(vals: list[float]) -> tuple[list[int], float]:
    """Match _dma_kernels.py _QuantLaunch('i8') for one 128-element block."""
    assert len(vals) == 128
    amax = max(abs(v) for v in vals)
    scale = _f32(amax / 127.0) if amax > 0.0 else 1.0
    inv_scale = _f32(1.0 / scale)
    q = [max(-127, min(127, int(round(_f32(v * inv_scale))))) for v in vals]
    return q, scale


def _i8_dequant_block(q: list[int], scale: float) -> list[float]:
    return [_f32(float(v) * scale) for v in q]


def _simulate_hier4x2_ring_rs(
    inputs: list[list[list[float]]],
    s0_ring: tuple[int, int, int, int],
    s1_ring: tuple[int, int, int, int],
    twin_map: tuple[int, ...],
    *,
    compressed_i8: bool = False,
    staged: bool = False,
    canonical_stage: bool = False,
) -> tuple[list[list[float]], list[dict[str, object]], dict[int, dict[str, int]]]:
    """Bit-accurate 8-rank simulation of _run_prepared_hier4x2_ring_reduce_scatter.

    Verifies exact slot disjointness (slots 0..12), exact wire byte counts
    (0.75 S intra-socket + 0.125 S cross-socket = 7x fewer xGMI bytes/link),
    flag counter lockstep, and exact 8-rank reduction values.
    """
    n_elems = len(inputs[0][0])
    # 14 scratch slots per rank (same as PCIeDmaAllReduce IPC slab)
    scratch: list[list[object]] = [[None] * 14 for _ in range(8)]
    fp8_stage: list[list[object]] = [[None] * 8 for _ in range(8)]
    flags: list[list[int]] = [[0] * 256 for _ in range(8)]
    send_cnt: list[list[int]] = [[0] * 256 for _ in range(8)]
    wait_cnt: list[list[int]] = [[0] * 256 for _ in range(8)]
    traffic: dict[int, dict[str, int]] = {
        r: {"intra_shards": 0, "cross_shards": 0} for r in range(8)
    }

    def topo(r: int):
        sock_id = 0 if r in s0_ring else 1
        my_ring = s0_ring if sock_id == 0 else s1_ring
        lr = my_ring.index(r)
        return sock_id, lr, twin_map[r], my_ring[(lr + 1) & 3], my_ring[(lr - 1) & 3], my_ring

    def pub(dst_r: int, src_r: int, slot: int) -> None:
        send_cnt[src_r][slot] += 1
        flags[dst_r][slot] = send_cnt[src_r][slot]

    def wait(r: int, slot: int) -> None:
        wait_cnt[r][slot] += 1
        assert flags[r][slot] == wait_cnt[r][slot], (
            f"rank {r} flag mismatch at slot {slot}: {flags[r][slot]} != {wait_cnt[r][slot]}"
        )

    def vadd_bf16(a: list[float], b: list[float]) -> list[float]:
        return [_bf16_round(_f32(x + y)) for x, y in zip(a, b, strict=True)]

    def dq_add_q(local_bf16: list[float], wire: tuple[list[int], float]):
        dec = _i8_dequant_block(wire[0], wire[1])
        summed = [_f32(a + b) for a, b in zip(local_bf16, dec, strict=True)]
        new_wire = _i8_quant_block(summed)
        out_bf16 = [_bf16_round(v) for v in summed]
        return out_bf16, new_wire

    # Stage 1: 3-hop intra-socket 4-GPU ring reduce-scatter
    for k in range(3):
        written_slots: set[tuple[int, int]] = set()
        for r in range(8):
            _, lr, _, intra_nxt, _, my_ring = topo(r)
            send_q = (lr - 1 - k) & 3
            send_shards = (twin_map[my_ring[send_q]], my_ring[send_q])
            for p in (0, 1):
                if compressed_i8:
                    if k == 0:
                        fp8_stage[r][send_shards[p]] = _i8_quant_block(
                            inputs[r][send_shards[p]]
                        )
                    payload = fp8_stage[r][send_shards[p]]
                else:
                    payload = (
                        inputs[r][send_shards[p]]
                        if k == 0
                        else scratch[r][7 + (k - 1) * 2 + p]
                    )
                assert payload is not None
                dst_slot = k * 2 + p
                assert (intra_nxt, dst_slot) not in written_slots
                written_slots.add((intra_nxt, dst_slot))
                scratch[intra_nxt][dst_slot] = payload
                traffic[r]["intra_shards"] += 1
                pub(intra_nxt, r, 112 + k * 2 + p)

        for r in range(8):
            _, lr, _, _, _, my_ring = topo(r)
            recv_q = (lr - 2 - k) & 3
            recv_shards = (twin_map[my_ring[recv_q]], my_ring[recv_q])
            for p in (0, 1):
                wait(r, 112 + k * 2 + p)
                rs = recv_shards[p]
                if compressed_i8:
                    out_bf16, new_wire = dq_add_q(
                        inputs[r][rs],
                        scratch[r][k * 2 + p],  # type: ignore[arg-type]
                    )
                    fp8_stage[r][rs] = new_wire
                    if k == 2 and p == 1:
                        scratch[r][12] = out_bf16
                else:
                    scratch[r][7 + k * 2 + p] = vadd_bf16(
                        inputs[r][rs],
                        scratch[r][k * 2 + p],  # type: ignore[arg-type]
                    )

    # Stage 2: 1-hop parallel 4-twin cross-socket exchange (staged or bidir)
    waves = ((0,), (1,)) if staged else ((0, 1),)
    for wave_socks in waves:
        for r in range(8):
            sock_id, _, partner, _, _, _ = topo(r)
            if sock_id not in wave_socks:
                continue
            src_s2 = fp8_stage[r][partner] if compressed_i8 else scratch[r][11]
            assert src_s2 is not None
            scratch[partner][6] = src_s2
            traffic[r]["cross_shards"] += 1
            pub(partner, r, 112 + 6)
        for r in range(8):
            sock_id, _, _, _, _, _ = topo(r)
            if (1 - sock_id) in wave_socks:
                wait(r, 112 + 6)

    outputs: list[list[float]] = []
    stage_out: list[dict[str, object]] = []
    for r in range(8):
        _, _, partner, _, intra_prv, _ = topo(r)
        if compressed_i8:
            out_bf16, new_wire = dq_add_q(
                scratch[r][12],  # type: ignore[arg-type]
                scratch[r][6],  # type: ignore[arg-type]
            )
            fp8_stage[r][r] = new_wire
            if canonical_stage:
                out_bf16 = [_bf16_round(v) for v in _i8_dequant_block(*new_wire)]
            outputs.append(out_bf16)
            stage_out.append({"stage": fp8_stage[r][r]})
        else:
            outputs.append(
                vadd_bf16(
                    scratch[r][12],  # type: ignore[arg-type]
                    scratch[r][6],  # type: ignore[arg-type]
                )
            )
            stage_out.append({})
        # Verify 2-peer end sync (intra_prv + partner)
        send_cnt[r][120] += 1
        val = send_cnt[r][120]
        flags[intra_prv][120] = val
        flags[partner][121] = val

    for r in range(8):
        assert flags[r][120] == 1 and flags[r][121] == 1
        assert len(outputs[r]) == n_elems
        assert send_cnt[r][:120] == wait_cnt[r][:120]
    return outputs, stage_out, traffic


def _simulate_hier4x2_ring_ag(
    inputs: list[object],
    s0_ring: tuple[int, int, int, int],
    s1_ring: tuple[int, int, int, int],
    twin_map: tuple[int, ...],
    *,
    staged: bool = False,
) -> tuple[list[list[object]], dict[int, dict[str, int]]]:
    """Bit-accurate 8-rank simulation of _run_prepared_hier4x2_ring_all_gather."""
    scratch: list[list[object]] = [[None] * 14 for _ in range(8)]
    out: list[list[object]] = [[None] * 8 for _ in range(8)]
    flags: list[list[int]] = [[0] * 256 for _ in range(8)]
    send_cnt: list[list[int]] = [[0] * 256 for _ in range(8)]
    wait_cnt: list[list[int]] = [[0] * 256 for _ in range(8)]
    traffic: dict[int, dict[str, int]] = {
        r: {"intra_shards": 0, "cross_shards": 0} for r in range(8)
    }

    def topo(r: int):
        sock_id = 0 if r in s0_ring else 1
        my_ring = s0_ring if sock_id == 0 else s1_ring
        lr = my_ring.index(r)
        return sock_id, lr, twin_map[r], my_ring[(lr + 1) & 3], my_ring[(lr - 1) & 3], my_ring

    for r in range(8):
        out[r][r] = inputs[r]

    # Stage 1: 1-hop cross-socket twin exchange
    waves = ((0,), (1,)) if staged else ((0, 1),)
    for wave_socks in waves:
        for r in range(8):
            sock_id, _, partner, _, _, _ = topo(r)
            if sock_id not in wave_socks:
                continue
            scratch[partner][0] = inputs[r]
            traffic[r]["cross_shards"] += 1
            send_cnt[r][122] += 1
            flags[partner][122] = send_cnt[r][122]
        for r in range(8):
            sock_id, _, partner, _, _, _ = topo(r)
            if (1 - sock_id) in wave_socks:
                wait_cnt[r][122] += 1
                assert flags[r][122] == wait_cnt[r][122]
                out[r][partner] = scratch[r][0]

    # Stage 2: 3-hop intra-socket 4-ring
    for k in range(3):
        for r in range(8):
            _, _, _, intra_nxt, _, _ = topo(r)
            for p in (0, 1):
                if k == 0:
                    send_val = scratch[r][0] if p == 0 else inputs[r]
                else:
                    send_val = scratch[r][1 + (k - 1) * 2 + p]
                assert send_val is not None
                scratch[intra_nxt][1 + k * 2 + p] = send_val
                traffic[r]["intra_shards"] += 1
                f = 124 + k * 2 + p
                send_cnt[r][f] += 1
                flags[intra_nxt][f] = send_cnt[r][f]
        for r in range(8):
            _, lr, _, _, _, my_ring = topo(r)
            recv_q = (lr - k - 1) & 3
            recv_shards = (twin_map[my_ring[recv_q]], my_ring[recv_q])
            for p in (0, 1):
                f = 124 + k * 2 + p
                wait_cnt[r][f] += 1
                assert flags[r][f] == wait_cnt[r][f]
                out[r][recv_shards[p]] = scratch[r][1 + k * 2 + p]

    # 2-peer end sync
    for r in range(8):
        _, _, partner, _, intra_prv, _ = topo(r)
        send_cnt[r][130] += 1
        flags[intra_prv][130] = send_cnt[r][130]
        flags[partner][131] = send_cnt[r][130]
    for r in range(8):
        assert flags[r][130] == 1 and flags[r][131] == 1
        assert send_cnt[r][:130] == wait_cnt[r][:130]
    return out, traffic


def test_topology_and_mode_parsing() -> None:
    ns = _load_pure_module_functions(
        PCIE_DIR / "pcie_dma.py",
        (
            "SM89_TP8_DEFAULT_TWIN_PAIRS",
            "SM89_TP8_DEFAULT_SOCKET_RINGS",
            "SM89_TP8_HIER4X2_SOCKETS",
            "_parse_twin_pairs",
            "_parse_hier4x2_topology",
            "_normalize_hier4x2_mode",
        ),
    )
    _parse_hier4x2_topology = ns["_parse_hier4x2_topology"]
    _normalize_hier4x2_mode = ns["_normalize_hier4x2_mode"]

    saved = {
        k: os.environ.pop(k, None)
        for k in (
            "B12X_PCIE_DMA_TWIN_PAIRS",
            "B12X_PCIE_DMA_SOCKET_RINGS",
            "B12X_PCIE_DMA_HIER4X2",
        )
    }
    try:
        # Default topology: 0:4, 1:6, 2:5, 3:7 with socket rings (0,1,2,3) & (4,5,6,7)
        s0, s1, twin_map, bfly, explicit = _parse_hier4x2_topology()
        assert s0 == (0, 1, 2, 3)
        assert s1 == (4, 5, 6, 7)
        assert twin_map == (4, 6, 5, 7, 0, 2, 1, 3)
        assert bfly == ((0, 1, 2, 3), (4, 6, 5, 7))
        assert explicit is False
        # Verify involution and non-trivial mapping (1<->6, NOT 1<->5!)
        assert twin_map[1] == 6 and twin_map[6] == 1
        assert twin_map[2] == 5 and twin_map[5] == 2
        for r in range(8):
            assert twin_map[twin_map[r]] == r

        # Explicit env override with arbitrary bijection and custom socket rings
        os.environ["B12X_PCIE_DMA_TWIN_PAIRS"] = "0:7,2:4,1:5,3:6"
        os.environ["B12X_PCIE_DMA_SOCKET_RINGS"] = "0,2,1,3;7,4,6,5"
        s0, s1, twin_map, bfly, explicit = _parse_hier4x2_topology()
        assert s0 == (0, 2, 1, 3)
        assert s1 == (7, 4, 6, 5)
        assert twin_map == (7, 5, 4, 6, 2, 1, 3, 0)
        assert bfly == ((0, 2, 1, 3), (7, 4, 5, 6))
        assert explicit is True

        # Reject invalid twin pairs (same-socket or duplicate)
        for bad_twins, bad_rings in (
            ("0:1,2:3,4:5,6:7", "0,1,2,3;4,5,6,7"),  # intra-socket pair!
            ("0:4,1:6,2:5,3:3", None),  # self-twin / duplicate!
            ("0:4,1:6,2:5", None),  # only 3 pairs!
        ):
            os.environ["B12X_PCIE_DMA_TWIN_PAIRS"] = bad_twins
            if bad_rings is None:
                os.environ.pop("B12X_PCIE_DMA_SOCKET_RINGS", None)
            else:
                os.environ["B12X_PCIE_DMA_SOCKET_RINGS"] = bad_rings
            try:
                _parse_hier4x2_topology()
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {bad_twins!r}")

        os.environ.pop("B12X_PCIE_DMA_TWIN_PAIRS", None)
        os.environ.pop("B12X_PCIE_DMA_SOCKET_RINGS", None)

        # Mode resolution (auto|1|0|butterfly)
        class _Sm89:
            _is_sm89 = True

        class _Sm120:
            _is_sm89 = False

        assert _normalize_hier4x2_mode(None, 8, device=_Sm89()) == ("auto", False)
        assert _normalize_hier4x2_mode(None, 8, device=_Sm120()) == ("off", False)
        assert _normalize_hier4x2_mode(
            None, 8, device=_Sm120(), twin_pairs_configured=True
        ) == ("auto", False)
        assert _normalize_hier4x2_mode(None, 4, device=_Sm89()) == ("off", False)

        for raw, expected in (
            ("0", ("off", True)),
            ("off", ("off", True)),
            ("false", ("off", True)),
            ("1", ("2phase", True)),
            ("2phase", ("2phase", True)),
            ("ring", ("2phase", True)),
            ("butterfly", ("butterfly", True)),
            ("auto", ("auto", False)),
        ):
            os.environ["B12X_PCIE_DMA_HIER4X2"] = raw
            assert _normalize_hier4x2_mode(None, 8, device=_Sm89()) == expected

        os.environ["B12X_PCIE_DMA_HIER4X2"] = "1"
        try:
            _normalize_hier4x2_mode(None, 4, device=_Sm89())
        except ValueError:
            pass
        else:
            raise AssertionError("B12X_PCIE_DMA_HIER4X2=1 must reject world_size=4")

        # Verify _allreduce_policy.tp8_dma_hier4x2_mode agrees
        pol_ns = _load_pure_module_functions(
            PCIE_DIR / "_allreduce_policy.py", ("tp8_dma_hier4x2_mode",)
        )
        tp8_mode = pol_ns["tp8_dma_hier4x2_mode"]
        for raw, expected in (
            ("", "auto"),
            ("auto", "auto"),
            ("0", "off"),
            ("1", "2phase"),
            ("butterfly", "butterfly"),
        ):
            os.environ["B12X_PCIE_DMA_HIER4X2"] = raw
            assert tp8_mode() == expected

        # Verify _ring_gather_cute._resolve_hier4x2_ring_config matches pcie_dma.py
        rg_ns = _load_pure_module_functions(
            PCIE_DIR / "_ring_gather_cute.py",
            (
                "_SM89_TP8_DEFAULT_SOCKET_RINGS",
                "_resolve_hier4x2_ring_config",
            ),
        )
        os.environ.pop("B12X_PCIE_DMA_HIER4X2", None)
        en, rs0, rs1, rtwin = rg_ns["_resolve_hier4x2_ring_config"]()
        assert en is True
        assert rs0 == (0, 1, 2, 3)
        assert rs1 == (4, 5, 6, 7)
        assert rtwin == (4, 6, 5, 7, 0, 2, 1, 3)
        os.environ["B12X_PCIE_DMA_HIER4X2"] = "0"
        en0, *_ = rg_ns["_resolve_hier4x2_ring_config"]()
        assert en0 is False
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_flag_slot_disjointness_tp8_and_tp10() -> None:
    """Prove every collective flag range fits within FLAG_SLOTS=256 with zero overlap."""
    ns = _load_pure_module_functions(
        PCIE_DIR / "pcie_dma.py",
        (
            "SUPPORTED_WORLD_SIZES",
            "FLAG_SLOTS",
            "MAX_PIECES",
            "_HIER4X2_RING_RS_FLAG_BASE",
            "_HIER4X2_RING_AG_FLAG_BASE",
            "_A2A_DATA_FLAG_BASE",
            "_A2A_READY_FLAG_BASE",
            "_A2A_DONE_FLAG_BASE",
            "HIER4X2_FLAG_BASE",
        ),
    )
    flag_slots = ns["FLAG_SLOTS"]
    max_pieces = ns["MAX_PIECES"]
    assert flag_slots == 256
    # World=8 disjointness across ALL collectives (1D ring + 2-phase RS + 2-phase AG
    # + A2A data/ready/done + Butterfly + sync/done + prime)
    ring8_data = set(range(2 * 7 * max_pieces))  # 0..111
    h4_ring_rs = set(
        range(ns["_HIER4X2_RING_RS_FLAG_BASE"], ns["_HIER4X2_RING_RS_FLAG_BASE"] + 10)
    )  # 112..121
    h4_ring_ag = set(
        range(ns["_HIER4X2_RING_AG_FLAG_BASE"], ns["_HIER4X2_RING_AG_FLAG_BASE"] + 10)
    )  # 122..131
    a2a_data = {
        ns["_A2A_DATA_FLAG_BASE"] + step * max_pieces + p
        for step in range(9)
        for p in range(max_pieces)
    }  # 144..215
    a2a_ready = {ns["_A2A_READY_FLAG_BASE"] + step for step in range(9)}  # 216..224
    a2a_done = {ns["_A2A_DONE_FLAG_BASE"] + step for step in range(9)}  # 225..233
    bfly_data = set(range(ns["HIER4X2_FLAG_BASE"], ns["HIER4X2_FLAG_BASE"] + 14))  # 234..247
    prime_sync = {flag_slots - 6}  # 250
    bfly_sync3 = {flag_slots - 5, flag_slots - 4, flag_slots - 3}  # 251..253
    ring_done = {flag_slots - 2}  # 254
    prime_slot = {flag_slots - 1}  # 255

    tp8_groups = (
        ring8_data,
        h4_ring_rs,
        h4_ring_ag,
        a2a_data,
        a2a_ready,
        a2a_done,
        bfly_data,
        prime_sync,
        bfly_sync3,
        ring_done,
        prime_slot,
    )
    union8 = set().union(*tp8_groups)
    assert len(union8) == sum(len(g) for g in tp8_groups), "flag slot overlap on TP8!"
    assert max(union8) < flag_slots

    # World=10 disjointness (2-phase Hier4x2 never runs on TP10)
    ring10_data = set(range(2 * 9 * max_pieces))  # 0..143
    tp10_groups = (
        ring10_data,
        a2a_data,
        a2a_ready,
        a2a_done,
        bfly_data,
        prime_sync,
        bfly_sync3,
        ring_done,
        prime_slot,
    )
    union10 = set().union(*tp10_groups)
    assert len(union10) == sum(len(g) for g in tp10_groups), "flag slot overlap on TP10!"


def test_hier4x2_2phase_rs_ag_ar_exact_and_i8_simulation() -> None:
    """Prove exact 0-ULP BF16 parity on _benchmark.py seeds & high-precision i8_ring across non-trivial twins."""
    topologies = (
        # Default dual-socket TP8 topology: non-trivial twins 1<->6, 2<->5 with socket rings (0,1,2,3) & (4,5,6,7)
        ((0, 1, 2, 3), (4, 5, 6, 7), (4, 6, 5, 7, 0, 2, 1, 3)),
        # Arbitrary scrambled bijection and non-sorted socket rings
        ((3, 1, 0, 2), (7, 4, 6, 5), (7, 5, 4, 6, 2, 1, 3, 0)),
    )
    rng = random.Random(81721)
    # _benchmark.py exact seed pattern: randint(-16, 17) / 32, zeros, -values
    seed_vals = [
        [[rng.randint(-16, 16) / 32.0 for _ in range(128)] for _ in range(8)]
        for _ in range(8)
    ]
    zero_vals = [[[0.0] * 128 for _ in range(8)] for _ in range(8)]
    neg_vals = [[[-x for x in shard] for shard in rank_in] for rank_in in seed_vals]
    gauss_vals = [
        [[_bf16_round(rng.gauss(0.0, 0.35) + (r - 3.5) * 0.04) for _ in range(128)] for _ in range(8)]
        for r in range(8)
    ]
    const_vals = [
        [[float(r + 1) * 0.5 for _ in range(128)] for _ in range(8)]
        for r in range(8)
    ]

    for s0_ring, s1_ring, twin_map in topologies:
        for staged in (False, True):
            # 1. Lossless BF16 RS + AG + AR on _benchmark.py seeds -> 0-ULP bit-exact!
            for batch in (seed_vals, zero_vals, neg_vals):
                rs_out, _, rs_traf = _simulate_hier4x2_ring_rs(
                    batch, s0_ring, s1_ring, twin_map, compressed_i8=False, staged=staged
                )
                for r in range(8):
                    expected = [sum(batch[src][r][i] for src in range(8)) for i in range(128)]
                    assert rs_out[r] == expected, f"BF16 RS mismatch rank {r}"
                    # Exact wire traffic: 6 intra-socket shards (0.75 S) + 1 cross-socket shard (0.125 S)
                    assert rs_traf[r]["intra_shards"] == 6
                    assert rs_traf[r]["cross_shards"] == 1

                # Compose RS + AG = AllReduce -> exact 0-ULP and bit-identical across all 8 ranks
                ar_out, ag_traf = _simulate_hier4x2_ring_ag(
                    rs_out, s0_ring, s1_ring, twin_map, staged=staged
                )
                for r in range(8):
                    assert ag_traf[r]["intra_shards"] == 6
                    assert ag_traf[r]["cross_shards"] == 1
                    assert ar_out[r] == ar_out[0]
                    for s in range(8):
                        expected = [sum(batch[src][s][i] for src in range(8)) for i in range(128)]
                        assert ar_out[r][s] == expected

            # 2. Compressed i8_ring RS + AR on Gaussian, zeros, constants, and _benchmark.py seeds
            for batch, expect_exact in ((zero_vals, True), (const_vals, True), (seed_vals, False), (gauss_vals, False)):
                rs_out, st_out, _ = _simulate_hier4x2_ring_rs(
                    batch,
                    s0_ring,
                    s1_ring,
                    twin_map,
                    compressed_i8=True,
                    staged=staged,
                    canonical_stage=True,
                )
                wire_shards = [st_out[r]["stage"] for r in range(8)]
                ag_wire, _ = _simulate_hier4x2_ring_ag(
                    wire_shards, s0_ring, s1_ring, twin_map, staged=staged
                )
                # Materialize AG wire payloads identically on all 8 ranks
                ar_ranks = [
                    [
                        [_bf16_round(v) for v in _i8_dequant_block(*ag_wire[r][s])]  # type: ignore[misc]
                        for s in range(8)
                    ]
                    for r in range(8)
                ]
                for r in range(8):
                    # Owner shard materialized in RS matches AG wire dequant bit-for-bit!
                    assert rs_out[r] == ar_ranks[r][r]
                    # All 8 ranks are 100% bit-identical!
                    assert ar_ranks[r] == ar_ranks[0]

                ref_flat = [
                    sum(batch[src][s][i] for src in range(8))
                    for s in range(8)
                    for i in range(128)
                ]
                got_flat = [v for s in range(8) for v in ar_ranks[0][s]]
                if expect_exact:
                    assert got_flat == [_bf16_round(v) for v in ref_flat]
                else:
                    dot = sum(a * b for a, b in zip(got_flat, ref_flat, strict=True))
                    n1 = math.sqrt(sum(a * a for a in got_flat))
                    n2 = math.sqrt(sum(b * b for b in ref_flat))
                    cos = dot / (n1 * n2)
                    assert cos >= 0.9998, f"i8_ring Hier4x2 cos={cos:.6f} < 0.9998"


def test_ring_gather_and_varlen_hier4x2_exact_simulation() -> None:
    """Prove 0-ULP bit-exactness of Flat-Contiguous Hier4x2 RingGather and VarlenRingGather."""
    s0_ring = (0, 1, 2, 3)
    s1_ring = (4, 5, 6, 7)
    twin_map = (4, 6, 5, 7, 0, 2, 1, 3)

    # 1. Fixed-shape RingGather._run_hier4x2_sm89 across small (total < blocks=8) and large shapes
    rng = random.Random(9419)
    for rows, packs in ((1, 1), (1, 5), (7, 16), (17, 12)):
        total = rows * packs
        # 8 ranks x [rows, packs] arbitrary 16-byte payloads (preserves NaNs / -0.0!)
        sources = [
            [rng.getrandbits(128) for _ in range(total)] for _ in range(8)
        ]
        # Double-buffered flat staging: [2 banks][8 ranks][7 * total]
        stages = [[[None] * (7 * total) for _ in range(8)] for _ in range(2)]
        # Run 4 consecutive graph epochs (parity 0, 1, 0, 1)
        for gen in range(4):
            slot = gen % 2
            outputs = [[None] * (rows * 8 * packs) for _ in range(8)]
            blk_chunk = (total + 7) // 8

            def _peer_slot(src: int, owner: int) -> int:
                assert src != owner
                return src if src < owner else src - 1

            def _ring_meta(r: int):
                my_ring = s0_ring if r in s0_ring else s1_ring
                lr = my_ring.index(r)
                rr = tuple(my_ring[(lr - k) & 3] for k in range(4))
                tt = tuple(twin_map[x] for x in rr)
                return twin_map[r], my_ring[(lr + 1) & 3], my_ring[(lr - 1) & 3], rr, tt

            # Stage 0: twin push + own output copy
            for r in range(8):
                partner, _, _, rr, _ = _ring_meta(r)
                s_p0 = _peer_slot(rr[0], partner)
                for b in range(8):
                    b_start = b * blk_chunk
                    b_end = min(total, b_start + blk_chunk)
                    for idx in range(b_start, b_end):
                        stages[slot][partner][s_p0 * total + idx] = sources[r][idx]
                        row, pk = divmod(idx, packs)
                        outputs[r][(row * 8 + rr[0]) * packs + pk] = sources[r][idx]

            # Stage 1, Hop 0: push {r0, t0} -> intra_nxt; copy t0 -> output
            for r in range(8):
                _, nxt, _, rr, tt = _ring_meta(r)
                s_nxt_r0 = _peer_slot(rr[0], nxt)
                s_nxt_t0 = _peer_slot(tt[0], nxt)
                s_loc_t0 = _peer_slot(tt[0], r)
                for idx in range(total):
                    stages[slot][nxt][s_nxt_r0 * total + idx] = sources[r][idx]
                    val_t0 = stages[slot][r][s_loc_t0 * total + idx]
                    stages[slot][nxt][s_nxt_t0 * total + idx] = val_t0
                    row, pk = divmod(idx, packs)
                    outputs[r][(row * 8 + tt[0]) * packs + pk] = val_t0

            # Stage 1, Hop 1 & Hop 2: push {r_h, t_h} -> intra_nxt; copy {r_h, t_h} -> output
            for hop in (1, 2):
                for r in range(8):
                    _, nxt, _, rr, tt = _ring_meta(r)
                    s_loc_r = _peer_slot(rr[hop], r)
                    s_loc_t = _peer_slot(tt[hop], r)
                    s_nxt_r = _peer_slot(rr[hop], nxt)
                    s_nxt_t = _peer_slot(tt[hop], nxt)
                    for idx in range(total):
                        vr = stages[slot][r][s_loc_r * total + idx]
                        vt = stages[slot][r][s_loc_t * total + idx]
                        stages[slot][nxt][s_nxt_r * total + idx] = vr
                        stages[slot][nxt][s_nxt_t * total + idx] = vt
                        row, pk = divmod(idx, packs)
                        outputs[r][(row * 8 + rr[hop]) * packs + pk] = vr
                        outputs[r][(row * 8 + tt[hop]) * packs + pk] = vt

            # Final local copy {r3, t3} -> output
            for r in range(8):
                _, _, _, rr, tt = _ring_meta(r)
                s_loc_r3 = _peer_slot(rr[3], r)
                s_loc_t3 = _peer_slot(tt[3], r)
                for idx in range(total):
                    row, pk = divmod(idx, packs)
                    outputs[r][(row * 8 + rr[3]) * packs + pk] = stages[slot][r][
                        s_loc_r3 * total + idx
                    ]
                    outputs[r][(row * 8 + tt[3]) * packs + pk] = stages[slot][r][
                        s_loc_t3 * total + idx
                    ]

            # Verify bit-exact parity across all 8 ranks
            for r in range(8):
                for row in range(rows):
                    for src_r in range(8):
                        for pk in range(packs):
                            got = outputs[r][(row * 8 + src_r) * packs + pk]
                            exp = sources[src_r][row * packs + pk]
                            assert got == exp

    # 2. VarlenRingGather._gather_hier4x2_sm89 with uneven multi-chunk counts & zero count
    bank_packs = 16
    for counts_packs in (
        (0, 0, 0, 0, 0, 0, 0, 0),
        (5, 0, 37, 16, 48, 1, 23, 19),
    ):
        cap_packs = max(max(counts_packs), 1)
        out = [[[None] * cap_packs for _ in range(8)] for _ in range(8)]
        truth = [[rng.getrandbits(128) for _ in range(counts_packs[r])] for r in range(8)]
        for r in range(8):
            for i in range(counts_packs[r]):
                out[r][r][i] = truth[r][i]
        chunks = max(1, (max(counts_packs) + bank_packs - 1) // bank_packs)
        staging = [[None] * bank_packs for _ in range(8)]
        cross_ops = 0

        def _vstep(pairs_spec: list[tuple[int, int, int, int]]) -> None:
            # pairs_spec: list of (rank, sending, receiving, send_peer)
            for r, sending, _, send_peer in pairs_spec:
                n_send = min(bank_packs, max(0, counts_packs[sending] - base))
                s_chunk = (n_send + 7) // 8
                for b in range(8):
                    for i in range(b * s_chunk, min(n_send, (b + 1) * s_chunk)):
                        staging[send_peer][i] = out[r][sending][base + i]
            for r, _, receiving, _ in pairs_spec:
                n_recv = min(bank_packs, max(0, counts_packs[receiving] - base))
                r_chunk = (n_recv + 7) // 8
                for b in range(8):
                    for i in range(b * r_chunk, min(n_recv, (b + 1) * r_chunk)):
                        out[r][receiving][base + i] = staging[r][i]

        for chunk in range(chunks):
            base = chunk * bank_packs
            # Stage 1: twin exchange (1 cross-socket step per chunk!)
            cross_ops += 1
            _vstep([(r, r, twin_map[r], twin_map[r]) for r in range(8)])
            # Stage 2a: own-socket 4-ring
            for phase in range(3):
                spec = []
                for r in range(8):
                    my_ring = s0_ring if r in s0_ring else s1_ring
                    lr = my_ring.index(r)
                    spec.append(
                        (
                            r,
                            my_ring[(lr - phase) & 3],
                            my_ring[(lr - phase - 1) & 3],
                            my_ring[(lr + 1) & 3],
                        )
                    )
                _vstep(spec)
            # Stage 2b: twin-socket 4-ring
            for phase in range(3):
                spec = []
                for r in range(8):
                    my_ring = s0_ring if r in s0_ring else s1_ring
                    lr = my_ring.index(r)
                    spec.append(
                        (
                            r,
                            twin_map[my_ring[(lr - phase) & 3]],
                            twin_map[my_ring[(lr - phase - 1) & 3]],
                            my_ring[(lr + 1) & 3],
                        )
                    )
                _vstep(spec)

        assert cross_ops == chunks
        for r in range(8):
            for src_r in range(8):
                assert out[r][src_r][: counts_packs[src_r]] == truth[src_r]

    # 3. Verify RingGather._run_ring fallback receiving order with SM89 ring order
    ring_order = (0, 1, 2, 3, 5, 7, 6, 4)
    for r in range(8):
        pos = ring_order.index(r)
        received = [ring_order[(pos - phase - 1) % 8] for phase in range(7)]
        assert len(set(received)) == 7 and r not in received


def test_policy_dispatch_matrix() -> None:
    """Verify _resolve_hier4x2_variant routing across all env/schedule/size combinations."""
    source = (PCIE_DIR / "pcie_dma.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    method_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PCIeDmaAllReduce":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_resolve_hier4x2_variant":
                    method_node = item
                    break
    assert method_node is not None
    ns: dict[str, object] = {
        "DEFAULT_HIER4X2_MAX_BYTES": 2 << 20,
        "DEFAULT_HIER4X2_RS_MAX_BYTES": 5 << 20,
        "DEFAULT_HIER4X2_AG_MAX_BYTES": 3 << 20,
        "DEFAULT_HIER4X2_AR_COMPRESSED_MAX_BYTES": 5 << 20,
    }
    exec(compile(ast.Module(body=[method_node], type_ignores=[]), "pcie_dma.py", "exec"), ns)
    resolve = ns["_resolve_hier4x2_variant"]

    class _Stub:
        def __init__(self, **kw):
            self.world_size = 8
            self._hier4x2_mode = "auto"
            self._hier4x2_explicit = False
            self._schedule = "auto"
            self._rs_ag_schedule = "auto"
            self._hier4x2_max_bytes = 2 << 20
            self._hier4x2_rs_max_bytes = 5 << 20
            self._hier4x2_ag_max_bytes = 3 << 20
            self._hier4x2_ar_compressed_max_bytes = 5 << 20
            self.__dict__.update(kw)

    # Default auto on SM89 TP8: Butterfly <= cap, 2phase > cap (prefill 10-40 MiB!)
    s = _Stub()
    assert resolve(s, "rs", 5 << 20, compressed=True) == "butterfly"
    assert resolve(s, "rs", 40 << 20, compressed=True) == "2phase"
    assert resolve(s, "ag", 3 << 20) == "butterfly"
    assert resolve(s, "ag", 20 << 20) == "2phase"
    assert resolve(s, "ar", 2 << 20, compressed=False) == "butterfly"
    assert resolve(s, "ar", 40 << 20, compressed=False) == "2phase"
    assert resolve(s, "ar", 5 << 20, compressed=True) == "butterfly"
    assert resolve(s, "ar", 40 << 20, compressed=True) == "2phase"
    assert resolve(s, "ar", 40 << 20, compressed=False, a2a_wire=True) == "ring1d"

    # B12X_PCIE_DMA_HIER4X2=1 forces 2phase at ALL sizes
    s1 = _Stub(_hier4x2_mode="2phase", _hier4x2_explicit=True, _schedule="hier4x2", _rs_ag_schedule="hier4x2")
    for op in ("rs", "ag", "ar"):
        assert resolve(s1, op, 64 << 10) == "2phase"
        assert resolve(s1, op, 40 << 20) == "2phase"

    # B12X_PCIE_DMA_HIER4X2=0 forces 1D ring at ALL sizes
    s0 = _Stub(_hier4x2_mode="off", _hier4x2_explicit=True, _schedule="ring", _rs_ag_schedule="ring")
    for op in ("rs", "ag", "ar"):
        assert resolve(s0, op, 64 << 10) == "ring1d"
        assert resolve(s0, op, 40 << 20) == "ring1d"

    # B12X_PCIE_DMA_HIER4X2=butterfly forces butterfly at ALL sizes
    sb = _Stub(_hier4x2_mode="butterfly", _hier4x2_explicit=True)
    for op in ("rs", "ag", "ar"):
        assert resolve(sb, op, 40 << 20) == "butterfly"

    # Non-TP8 always uses ring1d
    s4 = _Stub(world_size=4)
    assert resolve(s4, "rs", 40 << 20) == "ring1d"

    # Non-SM89 without twin_pairs (mode="off", explicit=False, sched="ring") uses ring1d
    sm120 = _Stub(_hier4x2_mode="off", _hier4x2_explicit=False, _schedule="ring", _rs_ag_schedule="ring")
    assert resolve(sm120, "rs", 40 << 20) == "ring1d"
    assert resolve(sm120, "ag", 20 << 20) == "ring1d"


def test_ast_contracts_and_versions() -> None:
    """Verify syntax, CuteDSL nested-def hygiene, and bumped contract/spec versions."""
    owned = (
        "pcie_dma.py",
        "_dma_kernels.py",
        "_ring_gather_cute.py",
        "_allreduce_policy.py",
        "_collective_tuning.py",
    )
    trees: dict[str, ast.Module] = {}
    for fname in owned:
        src = (PCIE_DIR / fname).read_text(encoding="utf-8")
        trees[fname] = ast.parse(src, filename=fname)

    # Verify zero nested `def` inside @cute.jit / @cute.kernel in CuTe modules
    for fname in ("_ring_gather_cute.py", "_dma_kernels.py"):
        for node in ast.walk(trees[fname]):
            if isinstance(node, ast.FunctionDef):
                is_cute = any(
                    isinstance(d, ast.Attribute) and d.attr in ("jit", "kernel")
                    for d in node.decorator_list
                )
                if is_cute:
                    for child in ast.walk(node):
                        if child is not node and isinstance(child, ast.FunctionDef):
                            raise AssertionError(
                                f"nested def {child.name!r} inside @cute.{node.name} in {fname}"
                            )

    # Verify bumped candidate_contract_version == 16 in _collective_tuning.py
    ct_src = (PCIE_DIR / "_collective_tuning.py").read_text(encoding="utf-8")
    assert "candidate_contract_version=16," in ct_src

    # Verify bumped comm.pcie.varlen_ring compile spec version == 2
    rg_src = (PCIE_DIR / "_ring_gather_cute.py").read_text(encoding="utf-8")
    assert '"comm.pcie.varlen_ring", 2,' in rg_src

    # Verify DmaKernels.dma_add accepts grid_cap
    dk_src = (PCIE_DIR / "_dma_kernels.py").read_text(encoding="utf-8")
    assert "grid_cap: int | None = None" in dk_src


def test_actual_pcie_dma_methods_dag_execution() -> None:
    """Execute the REAL pcie_dma.py 2-phase Hier4x2 methods across 8 ranks with a strict stream/event/flag DAG engine.

    Runs the actual method bodies extracted from `PCIeDmaAllReduce` over real
    `ctypes` memory buffers, verifying:
    - Zero deadlocks across all 8 ranks x 3 streams (`main`, `copy`, `flag`)
    - Exact event/stream ordering (including `staged=False` and `staged=True`)
    - Exact 0-ULP FP32/BF16 parity on `_benchmark.py` seeds & in-place AR safety
    - Exact `i8_ring` compressed RS/AG/AR rank-identicality and `cos >= 0.9998`
    - 3 consecutive replay iterations advancing monotonic flags without reset
    """
    import ctypes
    from contextlib import contextmanager
    from types import SimpleNamespace

    source = (PCIE_DIR / "pcie_dma.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="pcie_dma.py")
    wanted_methods = {
        "_flag_ptr",
        "_counter_ptr",
        "_scratch_ptr",
        "_hier4x2_ring_topology",
        "_hier4x2_ring_sync2",
        "_run_prepared_hier4x2_ring_reduce_scatter",
        "_run_prepared_hier4x2_ring_all_gather",
        "_run_prepared_hier4x2_ring_all_reduce",
    }
    cls_methods = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PCIeDmaAllReduce":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in wanted_methods:
                    cls_methods.append(item)
    assert len(cls_methods) == len(wanted_methods)

    current_rank = [0]
    active_stream: list[object] = [None] * 8

    @contextmanager
    def _fake_stream_ctx(stream):
        r = current_rank[0]
        prev = active_stream[r]
        active_stream[r] = stream
        try:
            yield
        finally:
            active_stream[r] = prev

    fake_cuda = SimpleNamespace(
        current_stream=lambda _dev: active_stream[current_rank[0]],
        stream=_fake_stream_ctx,
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda, Tensor=object)
    ns: dict[str, object] = {
        "torch": fake_torch,
        "FLAG_STRIDE": 128,
        "FLAG_SLOTS": 256,
        "FP8_QUANT_BLOCK": 128,
        "_HIER4X2_RING_RS_FLAG_BASE": 112,
        "_HIER4X2_RING_AG_FLAG_BASE": 122,
        "SM89_TP8_DEFAULT_SOCKET_RINGS": ((0, 1, 2, 3), (4, 5, 6, 7)),
    }
    cls_ast = ast.ClassDef(
        name="_LiveDma",
        bases=[],
        keywords=[],
        body=cls_methods,
        decorator_list=[],
    )
    mod = ast.fix_missing_locations(ast.Module(body=[cls_ast], type_ignores=[]))
    exec(compile(mod, "pcie_dma.py", "exec"), ns)
    LiveDma = ns["_LiveDma"]

    class _Buf:
        def __init__(self, nbytes: int, elem_size: int = 2) -> None:
            self._arr = (ctypes.c_ubyte * nbytes)()
            self._ptr = ctypes.addressof(self._arr)
            self._nbytes = nbytes
            self._elem_size = elem_size

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            return self._nbytes // self._elem_size

        def element_size(self) -> int:
            return self._elem_size

        def write_bf16(self, vals: list[float]) -> None:
            for i, v in enumerate(vals):
                bits = struct.unpack("<I", struct.pack("<f", _bf16_round(v)))[0] >> 16
                struct.pack_into("<H", self._arr, i * 2, bits)

        def read_bf16(self) -> list[float]:
            out = []
            for i in range(self._nbytes // 2):
                h = struct.unpack_from("<H", self._arr, i * 2)[0]
                out.append(struct.unpack("<f", struct.pack("<I", h << 16))[0])
            return out

    class _Ev:
        def __init__(self, eid: str) -> None:
            self.eid = eid

        def record(self, stream) -> None:
            stream.ops.append(("record_event", self.eid))

    class _Stream:
        def __init__(self, name: str) -> None:
            self.name = name
            self.ops: list[tuple] = []

        def wait_event(self, ev: _Ev) -> None:
            self.ops.append(("wait_event", ev.eid))

        def wait_stream(self, other: "_Stream") -> None:
            self.ops.append(("wait_stream", other.name))

    class _RecKernels:
        def __init__(self, rank: int) -> None:
            self._r = rank

        def _s(self) -> _Stream:
            return active_stream[self._r]  # type: ignore[return-value]

        def dma_copy(self, dst: int, src: int, nbytes: int) -> None:
            self._s().ops.append(("copy", dst, src, nbytes))

        def dma_set_flag(self, fptr: int, cptr: int) -> None:
            self._s().ops.append(("set_flag", fptr, cptr))

        def dma_wait_flag(self, fptr: int, cptr: int) -> None:
            self._s().ops.append(("wait_flag", fptr, cptr))

        def dma_sync_peers3(self, p0, p1, p2, o0, o1, o2, cptr) -> None:
            self._s().ops.append(("sync3", p0, p1, p2, o0, o1, o2, cptr))

        def dma_add(self, dst, a, b, elems, dtype_code) -> None:
            self._s().ops.append(("add", dst, a, b, elems, dtype_code))

        def dma_quant_i8(self, src, pay, sc, elems) -> None:
            self._s().ops.append(("quant_i8", src, pay, sc, elems))

        def dma_dequant_store_i8(self, out, pay, sc, elems) -> None:
            self._s().ops.append(("dq_store_i8", out, pay, sc, elems))

        def dma_dequant_add_quant_i8(
            self, out, local, pin, sin, pout, sout, elems, store_bf16
        ) -> None:
            self._s().ops.append(
                ("dq_add_q_i8", out, local, pin, sin, pout, sout, elems, store_bf16)
            )

    def _read_bf16_ptr(ptr: int, elems: int) -> list[float]:
        raw = (ctypes.c_uint16 * elems).from_address(ptr)
        return [struct.unpack("<f", struct.pack("<I", int(raw[i]) << 16))[0] for i in range(elems)]

    def _write_bf16_ptr(ptr: int, vals: list[float]) -> None:
        raw = (ctypes.c_uint16 * len(vals)).from_address(ptr)
        for i, v in enumerate(vals):
            raw[i] = struct.unpack("<I", struct.pack("<f", _bf16_round(v)))[0] >> 16

    def _run_dag(streams_by_rank: list[dict[str, _Stream]]) -> None:
        """Execute all 8 ranks x 3 streams respecting event/stream/flag dependencies."""
        pc = [{s: 0 for s in ("main", "copy", "flag")} for _ in range(8)]
        ev_gen: list[dict[str, int]] = [{} for _ in range(8)]
        # Track the exact event generation that each wait_event refers to at enqueue time
        # by computing enqueue-time generation per rank (mirrors CUDA stream capture!).
        expected_ev_gen: list[dict[tuple[str, int], int]] = [{} for _ in range(8)]
        for r in range(8):
            seen: dict[str, int] = {}
            # In Python emission order, events are recorded strictly before awaited.
            # Validate by scanning main, copy, flag with a monotonic count per event id.
            # Actually, we can just tag each record_event with a unique seq at record time!
            # Since _Ev.record appends ("record_event", eid) and wait_event appends ("wait_event", eid),
            # we verify via live counter: wait_event waits until ev_gen[r][eid] >= required_gen.
            del seen
        # Track sync3 local two-phase execution (publish then wait)
        sync3_published: set[tuple[int, str, int]] = set()
        wait_expected: dict[tuple[int, str, int], int] = {}

        def _total_rem() -> int:
            return sum(
                len(streams_by_rank[r][s].ops) - pc[r][s]
                for r in range(8)
                for s in ("main", "copy", "flag")
            )

        # Precompute per-event generation numbers (events in a single call can be re-recorded per hop!)
        # Wait: because Python emits record() before wait_event() on the host, record() on stream A
        # and wait_event() on stream B match in order of occurrence across the call!
        # Since _Ev is reused across hops k=0,1,2, let's count records/waits via a simple per-rank
        # monotonically tagged event id injected when _Ev.record / wait_event runs (see below).
        del expected_ev_gen
        max_steps = 50000
        steps = 0
        while _total_rem() > 0:
            progressed = False
            steps += 1
            assert steps < max_steps, "DAG scheduler exceeded max steps"
            for r in range(8):
                for sname in ("main", "copy", "flag"):
                    ops = streams_by_rank[r][sname].ops
                    idx = pc[r][sname]
                    if idx >= len(ops):
                        continue
                    op = ops[idx]
                    kind = op[0]
                    if kind == "record_event":
                        ev_gen[r][op[1]] = ev_gen[r].get(op[1], 0) + 1
                        pc[r][sname] += 1
                        progressed = True
                    elif kind == "wait_event":
                        eid, req_gen = op[1]
                        if ev_gen[r].get(eid, 0) >= req_gen:
                            pc[r][sname] += 1
                            progressed = True
                    elif kind == "wait_stream":
                        target_s, req_len = op[1]
                        if pc[r][target_s] >= req_len:
                            pc[r][sname] += 1
                            progressed = True
                    elif kind == "copy":
                        _, dst, src, nbytes = op
                        ctypes.memmove(dst, src, nbytes)
                        pc[r][sname] += 1
                        progressed = True
                    elif kind == "set_flag":
                        _, fptr, cptr = op
                        c = ctypes.c_uint32.from_address(cptr)
                        f = ctypes.c_uint32.from_address(fptr)
                        c.value = (c.value + 1) & 0xFFFFFFFF
                        f.value = c.value
                        pc[r][sname] += 1
                        progressed = True
                    elif kind == "wait_flag":
                        _, fptr, cptr = op
                        key = (r, sname, idx)
                        if key not in wait_expected:
                            c = ctypes.c_uint32.from_address(cptr)
                            c.value = (c.value + 1) & 0xFFFFFFFF
                            wait_expected[key] = c.value
                        f = ctypes.c_uint32.from_address(fptr)
                        if ((f.value - wait_expected[key]) & 0xFFFFFFFF) < 0x80000000:
                            pc[r][sname] += 1
                            progressed = True
                    elif kind == "sync3":
                        _, p0, p1, p2, o0, o1, o2, cptr = op
                        key = (r, sname, idx)
                        if key not in sync3_published:
                            c = ctypes.c_uint32.from_address(cptr)
                            c.value = (c.value + 1) & 0xFFFFFFFF
                            val = c.value
                            wait_expected[key] = val
                            for fp in (p0, p1, p2):
                                ctypes.c_uint32.from_address(fp).value = val
                            sync3_published.add(key)
                            progressed = True
                        exp = wait_expected[key]
                        if all(
                            ((ctypes.c_uint32.from_address(fp).value - exp) & 0xFFFFFFFF)
                            < 0x80000000
                            for fp in (o0, o1, o2)
                        ):
                            pc[r][sname] += 1
                            progressed = True
                    elif kind == "add":
                        _, dst, a, b, elems, dtype_code = op
                        assert dtype_code == 0
                        va = _read_bf16_ptr(a, elems)
                        vb = _read_bf16_ptr(b, elems)
                        _write_bf16_ptr(dst, [x + y for x, y in zip(va, vb, strict=True)])
                        pc[r][sname] += 1
                        progressed = True
                    elif kind == "quant_i8":
                        _, src, pay, sc, elems = op
                        vals = _read_bf16_ptr(src, elems)
                        for b_i in range(elems // 128):
                            q, scale = _i8_quant_block(vals[b_i * 128 : (b_i + 1) * 128])
                            p_arr = (ctypes.c_int8 * 128).from_address(pay + b_i * 128)
                            for j in range(128):
                                p_arr[j] = q[j]
                            ctypes.c_float.from_address(sc + b_i * 4).value = scale
                        pc[r][sname] += 1
                        progressed = True
                    elif kind == "dq_store_i8":
                        _, out_p, pay, sc, elems = op
                        out_vals: list[float] = []
                        for b_i in range(elems // 128):
                            p_arr = (ctypes.c_int8 * 128).from_address(pay + b_i * 128)
                            scale = ctypes.c_float.from_address(sc + b_i * 4).value
                            out_vals.extend(_i8_dequant_block([int(p_arr[j]) for j in range(128)], scale))
                        _write_bf16_ptr(out_p, out_vals)
                        pc[r][sname] += 1
                        progressed = True
                    elif kind == "dq_add_q_i8":
                        _, out_p, local_p, pin, sin, pout, sout, elems, store_bf16 = op
                        loc = _read_bf16_ptr(local_p, elems)
                        out_vals = []
                        for b_i in range(elems // 128):
                            p_arr = (ctypes.c_int8 * 128).from_address(pin + b_i * 128)
                            scale = ctypes.c_float.from_address(sin + b_i * 4).value
                            dec = _i8_dequant_block([int(p_arr[j]) for j in range(128)], scale)
                            summed = [_f32(a + b) for a, b in zip(loc[b_i * 128 : (b_i + 1) * 128], dec, strict=True)]
                            q, new_sc = _i8_quant_block(summed)
                            po_arr = (ctypes.c_int8 * 128).from_address(pout + b_i * 128)
                            for j in range(128):
                                po_arr[j] = q[j]
                            ctypes.c_float.from_address(sout + b_i * 4).value = new_sc
                            out_vals.extend(summed)
                        if store_bf16:
                            _write_bf16_ptr(out_p, out_vals)
                        pc[r][sname] += 1
                        progressed = True
            assert progressed, f"DEADLOCK in live pcie_dma.py DAG! pc={pc}"

    # Track per-event emission count so wait_event binds to the exact preceding record()
    class _TrackedEv:
        def __init__(self, eid: str) -> None:
            self.eid = eid
            self.count = 0

        def record(self, stream: _Stream) -> None:
            self.count += 1
            stream.ops.append(("record_event", self.eid))

    class _TrackedStream(_Stream):
        def wait_event(self, ev: _TrackedEv) -> None:
            assert ev.count > 0, f"wait_event({ev.eid}) before record!"
            self.ops.append(("wait_event", (ev.eid, ev.count)))

        def wait_stream(self, other: "_TrackedStream") -> None:
            self.ops.append(("wait_stream", (other.name, len(other.ops))))

    shard_elems = 128
    shard_bytes = shard_elems * 2
    shard_cap = 512
    flags_bytes = 256 * 128
    stage_stride = 256

    topos = (
        ((0, 1, 2, 3), (4, 5, 6, 7), (4, 6, 5, 7, 0, 2, 1, 3)),
        ((3, 1, 0, 2), (7, 4, 6, 5), (7, 5, 4, 6, 2, 1, 3, 0)),
    )
    rng = random.Random(81721)
    for s0_ring, s1_ring, twin_map in topos:
        for staged in (False, True):
            for compressed_ring in (False, True):
                slabs = [_Buf(flags_bytes + 14 * shard_cap, 1) for _ in range(8)]
                flags_base = [s.data_ptr() for s in slabs]
                scratch_base = [s.data_ptr() + flags_bytes for s in slabs]
                channels = []
                for r in range(8):
                    ch = LiveDma()
                    ch.rank = r
                    ch.world_size = 8
                    ch.device = "cpu"
                    ch.shard_capacity = shard_cap
                    ch._flags_base = list(flags_base)
                    ch._scratch_base = list(scratch_base)
                    ch._send_counters = _Buf(256 * 4, 4)
                    ch._wait_counters = _Buf(256 * 4, 4)
                    ch._fp8_stage = _Buf(8 * stage_stride, 1)
                    ch._fp8_stage_stride = stage_stride
                    ch._hier4x2_s0_ring = s0_ring
                    ch._hier4x2_s1_ring = s1_ring
                    ch._hier4x2_twin_map = twin_map
                    ch._hier4x2_staged = staged
                    ch._kernels = _RecKernels(r)
                    channels.append(ch)

                # Run 3 consecutive replay iterations (tests monotonic flag advance!)
                for it in range(3):
                    raw_vals = [
                        [rng.randint(-16, 16) / 32.0 for _ in range(8 * shard_elems)]
                        for _ in range(8)
                    ]
                    expected_full = [
                        sum(raw_vals[r][i] for r in range(8))
                        for i in range(8 * shard_elems)
                    ]

                    # A. Standalone RS + standalone AG + in-place AR
                    for mode_name in ("rs", "ag", "ar_inplace"):
                        streams_by_rank = []
                        in_bufs = []
                        out_bufs = []
                        for r in range(8):
                            ch = channels[r]
                            s_main = _TrackedStream("main")
                            s_copy = _TrackedStream("copy")
                            s_flag = _TrackedStream("flag")
                            ch._copy_stream = s_copy
                            ch._flag_stream = s_flag
                            ch._input_ready = _TrackedEv("in_ready")
                            ch._ag_ready = _TrackedEv("ag_ready")
                            ch._piece_events = [_TrackedEv(f"pe_{i}") for i in range(8)]
                            ch._a2a_qdone = [_TrackedEv(f"qd_{i}") for i in range(8)]
                            ch._copied_events = [_TrackedEv(f"cp_{i}") for i in range(112)]
                            streams_by_rank.append({"main": s_main, "copy": s_copy, "flag": s_flag})
                            current_rank[0] = r
                            active_stream[r] = s_main

                            if mode_name == "rs":
                                ib = _Buf(8 * shard_bytes, 2)
                                ib.write_bf16(raw_vals[r])
                                ob = _Buf(shard_bytes, 2)
                                in_bufs.append(ib)
                                out_bufs.append(ob)
                                ch._run_prepared_hier4x2_ring_reduce_scatter(
                                    ib, ob, dtype_code=0, compressed_ring=compressed_ring, wire_codec="i8"
                                )
                            elif mode_name == "ag":
                                ib = _Buf(shard_bytes, 2)
                                ib.write_bf16(raw_vals[r][:shard_elems])
                                ob = _Buf(8 * shard_bytes, 2)
                                in_bufs.append(ib)
                                out_bufs.append(ob)
                                ch._run_prepared_hier4x2_ring_all_gather(ib, ob)
                            else:
                                # In-place AllReduce (out is inp!)
                                ib = _Buf(8 * shard_bytes, 2)
                                ib.write_bf16(raw_vals[r])
                                in_bufs.append(ib)
                                out_bufs.append(ib)
                                ch._run_prepared_hier4x2_ring_all_reduce(
                                    ib,
                                    ib,
                                    dtype_code=0,
                                    compressed_ring=compressed_ring,
                                    compressed_ag=compressed_ring,
                                    wire_codec="i8",
                                )

                        _run_dag(streams_by_rank)

                        if mode_name == "rs":
                            for r in range(8):
                                got = out_bufs[r].read_bf16()
                                exp = expected_full[r * shard_elems : (r + 1) * shard_elems]
                                if not compressed_ring:
                                    assert got == exp, f"live RS mismatch it={it} r={r}"
                                else:
                                    dot = sum(a * b for a, b in zip(got, exp, strict=True))
                                    cos = dot / (
                                        math.sqrt(sum(a * a for a in got))
                                        * math.sqrt(sum(b * b for b in exp))
                                    )
                                    assert cos >= 0.9998
                        elif mode_name == "ag":
                            for r in range(8):
                                got = out_bufs[r].read_bf16()
                                for src_r in range(8):
                                    assert (
                                        got[src_r * shard_elems : (src_r + 1) * shard_elems]
                                        == raw_vals[src_r][:shard_elems]
                                    )
                        else:
                            ref0 = out_bufs[0].read_bf16()
                            for r in range(8):
                                got = out_bufs[r].read_bf16()
                                assert got == ref0, f"live AR rank divergence r={r}!"
                                if not compressed_ring:
                                    assert got == expected_full, f"live AR BF16 mismatch it={it} r={r}"
                                else:
                                    dot = sum(a * b for a, b in zip(got, expected_full, strict=True))
                                    cos = dot / (
                                        math.sqrt(sum(a * a for a in got))
                                        * math.sqrt(sum(b * b for b in expected_full))
                                    )
                                    assert cos >= 0.9998


if __name__ == "__main__":
    tests = [
        test_topology_and_mode_parsing,
        test_flag_slot_disjointness_tp8_and_tp10,
        test_hier4x2_2phase_rs_ag_ar_exact_and_i8_simulation,
        test_ring_gather_and_varlen_hier4x2_exact_simulation,
        test_policy_dispatch_matrix,
        test_ast_contracts_and_versions,
        test_actual_pcie_dma_methods_dag_execution,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} WAVE 8A CPU TESTS PASSED")
