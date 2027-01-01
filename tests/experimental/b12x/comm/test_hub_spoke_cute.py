"""CPU unit tests for ABI-16 hub-and-spoke CuTe protocol helpers and runtime."""

from __future__ import annotations

import struct
from dataclasses import replace

import pytest
import torch

from b12x.comm.roce import (
    HUB_SPOKE_ABI_VERSION,
    HUB_SPOKE_TUNING,
    WIRE_DTYPES,
    RoceHubSpokeConfig,
    RoceHubSpokeQuery,
    RoceHubSpokeRuntime,
    plan_hub_spoke,
)
from b12x.comm.roce._hub_spoke_cute import (
    CTRL15_CREDIT,
    CTRL15_ERROR,
    CTRL15_ERROR_HCA,
    CTRL15_ERROR_KIND,
    CTRL15_ERROR_PEER,
    CTRL15_PIPE_DONE,
    CTRL15_SEQ,
    CTRL15_SLOT_KIND,
    CTRL15_SLOT_NBYTES,
    CTRL16_HUB_RANK,
    CTRL16_PEER_NBYTES,
    CTRL16_PEER_OFFSET,
    CTRL16_PROXY_ABORT,
    KIND_HUB_SPOKE_GATHER,
    KIND_HUB_SPOKE_SCATTER,
    PACKET_HEADER_BYTES,
    PAYLOAD_FORMAT_BF16,
    PAYLOAD_FORMAT_FP8_E4M3_UE8M0,
    ROCE_ABI_VERSION_16,
    ROCE_CTRL_BYTES,
    ROCE_FLAG_STRIDE,
    ROCE_MAX_PEERS,
    ROCE_SLOTS,
    AfdPacketHeader,
    HubSpokeLaunchers,
    compute_abi16_layout,
    compute_slot_bytes,
    credit_ctrl_off,
    flag_byte_offset,
    fp8_groups_per_row,
    gather_packet_layout,
    hidden_row_wire_bytes,
    pack_gather_packet,
    pack_scatter_packet,
    peer_nbytes_ctrl_off,
    peer_offset_ctrl_off,
    recv_slot_offset,
    scatter_packet_layout,
    send_slot_offset,
    unpack_gather_packet,
    unpack_scatter_packet,
)
from b12x.comm.roce._hub_spoke_preparation import compile_hub_spoke
from b12x.preparation import DeviceIdentity, FrozenMapping


SM121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")


class _MockAbi16Proxy:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.closed = False
        self.connected = False
        self.started = False
        self.peer_layouts = None
        self._failed = False
        self._error = ""

    def local_blob(self) -> bytes:
        return b"\x00" * 16

    def connect(self, blobs, routes) -> None:
        self.connected = True
        self.routes = routes

    def set_peer_layouts(self, layouts) -> None:
        self.peer_layouts = layouts

    def start(self) -> None:
        self.started = True

    def failed(self) -> bool:
        return self._failed

    def error(self) -> str:
        return self._error

    def stats(self) -> dict[str, int]:
        return {"ops_posted": 0}

    def close(self) -> None:
        self.closed = True


class _FakeCoreStorage:
    def __init__(self):
        self.transports = []
        self.host_regions = []

    def host_allocate(self, name: str, shape: tuple[int, ...], dtype: torch.dtype):
        t = torch.zeros(shape, dtype=dtype)
        self.host_regions.append((name, t))
        return t


def _recording_launchers(role: str, wire_dtype: str, threads: int, log: list[tuple]):
    def _rec(tag: str):
        def _fn(*args, **kwargs):
            log.append((tag, wire_dtype, threads, args, kwargs))

        return _fn

    if role == "hub":
        return HubSpokeLaunchers(
            role=role,
            wire_dtype=wire_dtype,
            threads=threads,
            send_wait=_rec("send_wait"),
            hub_scatter_single=_rec("hub_scatter_single"),
            hub_scatter_multi=_rec("hub_scatter_multi"),
            hub_gather_wait=_rec("hub_gather_wait"),
            hub_gather_single=_rec("hub_gather_single"),
            hub_gather_multi=_rec("hub_gather_multi"),
        )
    return HubSpokeLaunchers(
        role=role,
        wire_dtype=wire_dtype,
        threads=threads,
        send_wait=_rec("send_wait"),
        peer_recv_wait=_rec("peer_recv_wait"),
        peer_recv_single=_rec("peer_recv_single"),
        peer_recv_multi=_rec("peer_recv_multi"),
        peer_gather_send_single=_rec("peer_gather_send_single"),
        peer_gather_send_multi=_rec("peer_gather_send_multi"),
    )


def test_abi16_constants_and_control_offsets():
    assert ROCE_ABI_VERSION_16 == HUB_SPOKE_ABI_VERSION == 16
    assert ROCE_CTRL_BYTES == 8192
    assert ROCE_FLAG_STRIDE == 128
    assert ROCE_SLOTS == 2
    assert ROCE_MAX_PEERS == 16
    assert CTRL15_SEQ == 0x0000
    assert CTRL15_ERROR == 0x0008
    assert CTRL15_SLOT_NBYTES == 0x0010
    assert CTRL15_SLOT_KIND == 0x0018
    assert CTRL15_ERROR_PEER == 0x0030
    assert CTRL15_ERROR_HCA == 0x0034
    assert CTRL15_ERROR_KIND == 0x0038
    assert CTRL15_PIPE_DONE == 0x0080
    assert CTRL15_CREDIT == 0x1500
    assert CTRL16_PEER_OFFSET == 0x1600
    assert CTRL16_PEER_NBYTES == 0x1700
    assert CTRL16_HUB_RANK == 0x1780
    assert CTRL16_PROXY_ABORT == 0x1788
    assert KIND_HUB_SPOKE_SCATTER == 10
    assert KIND_HUB_SPOKE_GATHER == 11

    assert peer_offset_ctrl_off(0, 0) == 0x1600
    assert peer_offset_ctrl_off(0, 3) == 0x1600 + 3 * 8
    assert peer_offset_ctrl_off(1, 2) == 0x1600 + (16 + 2) * 8
    assert peer_nbytes_ctrl_off(0, 0) == 0x1700
    assert peer_nbytes_ctrl_off(1, 5) == 0x1700 + (16 + 5) * 4
    assert credit_ctrl_off(0) == 0x1500
    assert credit_ctrl_off(7) == 0x1500 + 56

    assert flag_byte_offset(0x1000, src_rank=0, slot=1, n_rail=2, rail=0) == 0x1000 + 2 * 128
    assert flag_byte_offset(0x1000, src_rank=2, slot=1, n_rail=2, rail=1) == 0x1000 + ((2 * 2 + 1) * 2 + 1) * 128
    assert send_slot_offset(0x5000, slot=1, slot_bytes=4096) == 0x5000 + 4096
    assert recv_slot_offset(0, src_rank=2, slot=1, slot_bytes=4096) == (2 * 2 + 1) * 4096

    layout = compute_abi16_layout(world_size=3, slot_bytes=8192)
    assert layout.recv_off == 0
    assert layout.flag_off == 3 * 2 * 8192
    assert layout.send_off == layout.flag_off + 3 * 2 * 2 * 128
    assert layout.ctrl_off == layout.send_off + 2 * 8192
    assert layout.total_bytes == layout.ctrl_off + 8192
    assert layout.credit_off == layout.ctrl_off + CTRL15_CREDIT
    assert layout.recv_region_len == layout.send_off


def test_packet_header_roundtrip_and_zero_token_slicing():
    hdr = AfdPacketHeader(
        seq=(1 << 40) + 7,
        layer_idx=19,
        t_live=12,
        flags=3,
        payload_format=PAYLOAD_FORMAT_FP8_E4M3_UE8M0,
        hidden_dim=5120,
        topk=6,
        reserved=(1, 2, 3, 4, 5, 6, 7, 8),
    )
    raw = hdr.pack()
    assert len(raw) == PACKET_HEADER_BYTES == 64
    assert AfdPacketHeader.unpack(raw) == hdr
    # Verify exact little-endian field positions.
    unpacked = struct.unpack("<QIIIIII8I", raw)
    assert unpacked[0] == hdr.seq
    assert unpacked[1] == 19
    assert unpacked[2] == 12
    assert unpacked[4] == PAYLOAD_FORMAT_FP8_E4M3_UE8M0

    # t_live == 0 sends 64-byte header only for both BF16 and FP8.
    for fmt in (PAYLOAD_FORMAT_BF16, PAYLOAD_FORMAT_FP8_E4M3_UE8M0):
        sl = scatter_packet_layout(0, 5120, 6, fmt)
        gl = gather_packet_layout(0, 5120, fmt)
        assert sl.live_nbytes == 64
        assert gl.live_nbytes == 64

    hidden = torch.randn((8, 64), dtype=torch.bfloat16)
    ids = torch.arange(8 * 6, dtype=torch.int32).reshape(8, 6)
    weights = torch.rand((8, 6), dtype=torch.float32)
    pkt0 = pack_scatter_packet(hidden, ids, weights, seq=5, layer_idx=2, t_live=0, wire_dtype="bf16")
    assert len(pkt0) == 64
    h0, x0, i0, w0 = unpack_scatter_packet(pkt0)
    assert h0.seq == 5 and h0.layer_idx == 2 and h0.t_live == 0
    assert x0.shape == (0, 64) and i0.shape == (0, 6) and w0.shape == (0, 6)

    gpkt0 = pack_gather_packet(hidden, seq=9, layer_idx=4, t_live=0, wire_dtype="fp8")
    assert len(gpkt0) == 64
    gh0, gx0 = unpack_gather_packet(gpkt0)
    assert gh0.seq == 9 and gh0.payload_format == PAYLOAD_FORMAT_FP8_E4M3_UE8M0 and gh0.t_live == 0
    assert gx0.shape == (0, 64)


def test_bf16_and_fp8_packet_byte_math_and_roundtrip():
    # For hidden_dim=5120:
    # BF16 row = 10240 B; FP8 row = 5120 data + 160 UE8M0 scales = 5280 B.
    assert fp8_groups_per_row(5120) == 160
    assert hidden_row_wire_bytes(5120, PAYLOAD_FORMAT_BF16) == 10240
    assert hidden_row_wire_bytes(5120, PAYLOAD_FORMAT_FP8_E4M3_UE8M0) == 5280
    sl_bf16 = scatter_packet_layout(3, 5120, 6, "bf16")
    sl_fp8 = scatter_packet_layout(3, 5120, 6, "fp8")
    assert sl_bf16.hidden_bytes == 3 * 10240
    assert sl_fp8.hidden_bytes == 3 * 5120
    assert sl_fp8.scales_bytes == 3 * 160
    assert sl_bf16.live_nbytes % 16 == 0 and sl_fp8.live_nbytes % 16 == 0
    assert sl_fp8.live_nbytes < sl_bf16.live_nbytes

    torch.manual_seed(0)
    hidden = torch.randn((5, 128), dtype=torch.bfloat16)
    hidden[2, :32] = 0.0  # ensure all-zero scale group handles cleanly
    ids = torch.randint(0, 64, (5, 6), dtype=torch.int32)
    weights = torch.rand((5, 6), dtype=torch.float32)

    # BF16 scatter/gather exact bit round-trip with dynamic t_live < capacity.
    sp_bf16 = pack_scatter_packet(hidden, ids, weights, seq=1, layer_idx=3, t_live=3, wire_dtype="bf16")
    assert len(sp_bf16) == scatter_packet_layout(3, 128, 6, "bf16").live_nbytes
    hdr, rx, ri, rw = unpack_scatter_packet(sp_bf16)
    assert hdr.t_live == 3 and hdr.seq == 1
    assert torch.equal(rx, hidden[:3])
    assert torch.equal(ri, ids[:3])
    assert torch.equal(rw, weights[:3])

    # FP8 scatter/gather round-trip accuracy and exact zero-group preservation.
    sp_fp8 = pack_scatter_packet(hidden, ids, weights, seq=2, layer_idx=3, t_live=3, wire_dtype="fp8")
    assert len(sp_fp8) == scatter_packet_layout(3, 128, 6, "fp8").live_nbytes
    hdr_f, rx_f, ri_f, rw_f = unpack_scatter_packet(sp_fp8)
    assert hdr_f.payload_format == PAYLOAD_FORMAT_FP8_E4M3_UE8M0
    assert torch.equal(ri_f, ids[:3]) and torch.equal(rw_f, weights[:3])
    assert torch.equal(rx_f[2, :32], torch.zeros(32, dtype=torch.bfloat16))
    assert torch.allclose(rx_f.float(), hidden[:3].float(), rtol=0.12, atol=0.05)

    gp_fp8 = pack_gather_packet(hidden, seq=4, layer_idx=7, t_live=4, wire_dtype="fp8")
    gh_f, gx_f = unpack_gather_packet(gp_fp8)
    assert gh_f.t_live == 4 and gh_f.seq == 4
    assert torch.allclose(gx_f, hidden[:4].float(), rtol=0.12, atol=0.05)

    # slot_bytes fits both wire formats and is 4096-aligned.
    sb = compute_slot_bytes(16, 5120, 6)
    assert sb % 4096 == 0
    assert sb >= scatter_packet_layout(16, 5120, 6, "bf16").live_nbytes
    assert sb >= scatter_packet_layout(16, 5120, 6, "fp8").live_nbytes


def test_roce_hub_spoke_runtime_contract_with_mock_proxy():
    # Without proxy_factory, must fail loudly (bundled C proxy is ABI-15 only).
    with pytest.raises(RuntimeError, match="ABI-16 proxy_factory"):
        RoceHubSpokeRuntime(
            None,
            "cpu",
            max_tokens=16,
            hidden_size=64,
            topk=6,
            rank=0,
            world_size=3,
        )

    hub_calls: list[tuple] = []
    peer_calls: list[tuple] = []
    hub_proxies: list[_MockAbi16Proxy] = []
    peer_proxies: list[_MockAbi16Proxy] = []
    storage = _FakeCoreStorage()

    def _mk_hub_proxy(**kw):
        p = _MockAbi16Proxy(**kw)
        hub_proxies.append(p)
        return p

    def _mk_peer_proxy(**kw):
        p = _MockAbi16Proxy(**kw)
        peer_proxies.append(p)
        return p

    hub = RoceHubSpokeRuntime(
        None,
        "cpu",
        max_tokens=16,
        hidden_size=64,
        topk=6,
        rank=0,
        world_size=3,
        hca_names=("hca-0", "hca-1"),
        traffic_class=42,
        lanes=2,
        wire_dtype="bf16",
        core_storage=storage,
        proxy_factory=_mk_hub_proxy,
        copy_blocks=4,
        launcher_factory=lambda w, r, h, t, wd, d: _recording_launchers("hub", wd, t, hub_calls),
    )
    peer = RoceHubSpokeRuntime(
        None,
        "cpu",
        max_tokens=16,
        hidden_size=64,
        topk=6,
        rank=1,
        world_size=3,
        hca_names=("hca-0", "hca-1"),
        traffic_class=42,
        lanes=2,
        wire_dtype="fp8",
        proxy_factory=_mk_peer_proxy,
        copy_blocks=1,
        launcher_factory=lambda w, r, h, t, wd, d: _recording_launchers("peer", wd, t, peer_calls),
    )

    assert hub.abi_version == 16 and hub.topology == "hub_spoke"
    assert hub_proxies[0].init_kwargs["star"] is True
    assert hub_proxies[0].init_kwargs["traffic_class"] == 42
    assert storage.transports == [hub] and len(storage.host_regions) == 1
    assert int(hub._scatter_seq.item()) == 0
    assert int(hub._gather_seq.item()) == 0
    assert int(peer._scatter_seq.item()) == 0
    assert int(peer._gather_seq.item()) == 0

    spec = hub.export_roce_spec()
    assert spec == hub.roce_spec() == hub.native_description()
    assert spec["proxy_abi"] == 16 and spec["star"] is True and spec["hub_rank"] == 0
    assert spec["scatter_seq"]["nbytes"] == 8 and spec["gather_seq"]["nbytes"] == 8
    counters_lo = spec["counters"]["address"]
    counters_hi = counters_lo + spec["counters"]["nbytes"]
    assert counters_lo <= spec["scatter_seq"]["address"]
    assert spec["scatter_seq"]["address"] + 8 <= counters_hi
    assert counters_lo <= spec["gather_seq"]["address"]
    assert spec["gather_seq"]["address"] + 8 <= counters_hi
    with hub.capture():
        pass
    assert spec["ctrl_bytes"] == 8192 and spec["traffic_class"] == 42
    assert len(spec["peer_layouts"]) == 3

    hidden = torch.randn((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 6), dtype=torch.int32)
    weights = torch.ones((4, 6), dtype=torch.float32)
    nvalid = torch.tensor([2], dtype=torch.int32)
    out = torch.empty((8, 64), dtype=torch.bfloat16)

    # Hub scatter_gather (copy_blocks=4 -> deadlock-free 2-stage wait + N-CTA pack/reduce).
    s1 = hub.begin_scatter(hidden, ids, weights, num_valid_tokens=nvalid, layer_idx=5)
    assert s1 == 1
    res = hub.finish_gather(out, bucket_tokens=8)
    assert res is out
    assert [c[0] for c in hub_calls] == [
        "send_wait",
        "hub_scatter_multi",
        "hub_gather_wait",
        "hub_gather_multi",
    ]

    # Switch wire_dtype to fp8 and copy_blocks=1 (fused single-CTA path).
    fp8_cfg = RoceHubSpokeConfig(
        backend="native",
        copy_threads=128,
        copy_blocks=1,
        rail_mode="dual_stripe",
        poll_backoff_ns=64,
        transfer_path="sm_copy",
        wire_dtype="fp8",
    )
    hub.prepare_hub_spoke(fp8_cfg)
    assert hub.wire_dtype == "fp8"
    hub_calls.clear()
    hub.scatter_gather(hidden, ids, weights, num_valid_tokens=nvalid, out=torch.empty_like(hidden))
    assert [c[0] for c in hub_calls] == ["hub_scatter_single", "hub_gather_single"]
    assert hub_calls[0][1] == "fp8" and hub_calls[0][2] == 128

    # Peer recv & gather send (copy_blocks=1).
    peer.peer_recv(hidden, ids, weights, nvalid, layer_idx=5)
    s_g = peer.peer_gather_send(hidden, num_valid_tokens=nvalid, layer_idx=5)
    assert s_g == 1
    assert [c[0] for c in peer_calls] == ["peer_recv_single", "peer_gather_send_single"]

    # Health check surfaces CTRL16_PROXY_ABORT.
    hub._ctrl_u64[CTRL16_PROXY_ABORT // 8] = 3
    with pytest.raises(RuntimeError, match="aborted"):
        hub.check_health()
    hub._ctrl_u64[CTRL16_PROXY_ABORT // 8] = 0
    hub.check_health()

    # Role guardrails.
    with pytest.raises(RuntimeError, match="non-hub"):
        hub.peer_recv(hidden, ids, weights)
    with pytest.raises(RuntimeError, match="hub rank"):
        peer.begin_scatter(hidden, ids, weights)

    # dispatch/combine + plan_hub_spoke compatibility.
    hub_calls.clear()
    q = RoceHubSpokeQuery(
        surface="HubSpokeTransport.dispatch",
        world_size=3,
        rank=0,
        topology="hub_spoke",
        peer_identities=("198.51.100.1", "198.51.100.2", "198.51.100.3"),
        hca_count=2,
        link_speed_gbps=200,
        traffic_class=42,
        payload_bytes=4 * 64 * 2,
        token_count=4,
        call=FrozenMapping({"dtype": "bfloat16", "wire_dtypes": ("bf16", "fp8")}),
        setup=FrozenMapping({}),
    )
    HUB_SPOKE_TUNING.validate_query(q, SM121)
    HUB_SPOKE_TUNING.validate_config(q, fp8_cfg, SM121)
    assert WIRE_DTYPES == ("bf16", "fp8")
    p_bf16 = compile_hub_spoke(
        HUB_SPOKE_TUNING.encode_query(q),
        0,
        {"backend": "native", "copy_threads": 256, "transfer_path": "sm_copy", "wire_dtype": "bf16"},
    )
    p_fp8 = compile_hub_spoke(
        HUB_SPOKE_TUNING.encode_query(q),
        0,
        {"backend": "native", "copy_threads": 256, "transfer_path": "sm_copy", "wire_dtype": "fp8"},
    )
    assert p_bf16[q.surface].__b12x_programs__ != p_fp8[q.surface].__b12x_programs__
    # Legacy compile_config without wire_dtype remains backward compatible.
    p_legacy = compile_hub_spoke(
        HUB_SPOKE_TUNING.encode_query(q),
        0,
        {"backend": "native", "copy_threads": 256, "transfer_path": "sm_copy"},
    )
    assert p_legacy[q.surface].__b12x_programs__ == p_bf16[q.surface].__b12x_programs__

    # plan_hub_spoke accepts RoceHubSpokeRuntime directly.
    plan = plan_hub_spoke(q, runtime=hub)
    assert plan.contract is HUB_SPOKE_TUNING

    # Rejects invalid wire_dtype in default query.
    q_default = replace(q, call=FrozenMapping({"dtype": "bfloat16"}))
    with pytest.raises(ValueError, match="wire_dtype"):
        HUB_SPOKE_TUNING.validate_config(q_default, fp8_cfg, SM121)

    hub.close()
    hub.close()  # idempotent
    assert hub_proxies[0].closed is True
    peer.close()
    assert peer_proxies[0].closed is True


def test_plan_star_routes_matches_subnets_with_asymmetric_hca_order():
    import ipaddress

    from b12x.comm.roce._routes import Endpoint
    from b12x.comm.roce.roce_hub_spoke import _plan_star_routes

    hub_eps = (
        Endpoint("hca0", ipaddress.IPv4Interface("192.0.2.112/24"), "0000:c2:00", None, ()),
        Endpoint("hca1", ipaddress.IPv4Interface("198.51.100.112/24"), "0000:c2:00", None, ()),
    )
    peer1_eps = (
        Endpoint("p_b", ipaddress.IPv4Interface("198.51.100.1/24"), "0002:01:00", None, ()),
        Endpoint("p_a", ipaddress.IPv4Interface("192.0.2.1/24"), "0000:01:00", None, ()),
    )
    peer2_eps = (
        Endpoint("p_b", ipaddress.IPv4Interface("198.51.100.2/24"), "0002:01:00", None, ()),
        Endpoint("p_a", ipaddress.IPv4Interface("192.0.2.2/24"), "0000:01:00", None, ()),
    )
    all_eps = (hub_eps, peer1_eps, peer2_eps)
    r0 = _plan_star_routes(all_eps, 0, 3, 2, hub_rank=0)
    r1 = _plan_star_routes(all_eps, 1, 3, 2, hub_rank=0)
    r2 = _plan_star_routes(all_eps, 2, 3, 2, hub_rank=0)
    assert r0[0] == [] and r0[1] == [(0, 1), (1, 0)] and r0[2] == [(0, 1), (1, 0)]
    assert r1 == [[(1, 0), (0, 1)], [], []]
    assert r2 == [[(1, 0), (0, 1)], [], []]


def test_cross_cta_counters_reset_and_alternate_grids():
    from pathlib import Path

    from b12x.comm.roce import _hub_spoke_cute, _hub_spoke_p8_fused

    assert _hub_spoke_cute.HUB_SPOKE_COMPILE_VERSION >= 2
    assert _hub_spoke_p8_fused.P8_FUSED_WIRE_COMPILE_VERSION >= 4

    cute_src = Path(_hub_spoke_cute.__file__).read_text(encoding="utf-8")
    p8_src = Path(_hub_spoke_p8_fused.__file__).read_text(encoding="utf-8")
    assert "% Uint32(gdim)" not in cute_src
    assert "% Uint32(gd)" not in p8_src
    assert cute_src.count("st_release_gpu_u32(") >= 4
    assert p8_src.count("st_release_gpu_u32(") >= 2

    hub_log: list[tuple] = []
    hub = RoceHubSpokeRuntime(
        None,
        "cpu",
        world_size=3,
        rank=0,
        hca_names=("hca-0", "hca-1"),
        max_tokens=4096,
        hidden_size=5120,
        topk=6,
        wire_dtype="fp8",
        copy_blocks_schedule=((1, 16), (64, 32), (512, 64), (4096, 128)),
        core_storage=_FakeCoreStorage(),
        launcher_factory=lambda w, r, h, t, wd, d: _recording_launchers("hub", wd, t, hub_log),
        proxy_factory=lambda **kw: _MockAbi16Proxy(**kw),
    )
    hub.prepare_hub_spoke(RoceHubSpokeConfig(wire_dtype="fp8", copy_threads=256, copy_blocks=16))
    for bucket in (1, 16, 64, 512, 4096, 1):
        h = torch.zeros((bucket, 5120), dtype=torch.bfloat16)
        ids = torch.zeros((bucket, 6), dtype=torch.int32)
        w = torch.zeros((bucket, 6), dtype=torch.float32)
        hub.begin_scatter(h, ids, w)
        hub.finish_gather(h, bucket_tokens=bucket)
    scatter_grids = [entry[4]["grid_x"] for entry in hub_log if entry[0] == "hub_scatter_multi"]
    gather_grids = [entry[4]["grid_x"] for entry in hub_log if entry[0] == "hub_gather_multi"]
    assert scatter_grids == [16, 32, 32, 64, 128, 16]
    assert gather_grids == [16, 32, 32, 64, 128, 16]

    peer_log: list[tuple] = []
    peer = RoceHubSpokeRuntime(
        None,
        "cpu",
        world_size=3,
        rank=1,
        hca_names=("hca-0", "hca-1"),
        max_tokens=4096,
        hidden_size=5120,
        topk=6,
        wire_dtype="fp8",
        core_storage=_FakeCoreStorage(),
        launcher_factory=lambda w, r, h, t, wd, d: _recording_launchers("peer", wd, t, peer_log),
        proxy_factory=lambda **kw: _MockAbi16Proxy(**kw),
    )
    peer.prepare_hub_spoke(RoceHubSpokeConfig(wire_dtype="fp8", copy_threads=256, copy_blocks=16))
    p8_grids = [peer._resolve_p8_fused_grid(t, None) for t in (1, 4, 8, 16, 32, 16, 1)]
    assert p8_grids == [10, 40, 80, 160, 192, 160, 10]
    hub.close()
    peer.close()
