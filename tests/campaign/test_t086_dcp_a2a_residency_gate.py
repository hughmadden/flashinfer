"""T086 / DSF-B086: PCIe DCP A2A residency gate checks static 64 blocks, not launched grid.

Raw leads S03-04 and S13-10 (issue #544 / PR #553).  Construction gates on
``DCP_A2A_REQUIRED_SMS = _MAX_BLOCKS = 64`` (and ``64 * max_concurrent_channels``
for pools) even though ``_dcp_preparation`` launches a ``block_limit`` grid
(default 16).  Small-SM partitions and multi-channel pools are refused, and
mismatched constructor block_limit overrides are not part of the cross-rank
contract.  This CPU test ports the #553 residency/capacity contract subset.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _fake_tensor(shape, dtype, ptr):
    def strides():
        out = []
        stride = 1
        for size in reversed(shape):
            out.append(stride)
            stride *= size
        out.reverse()
        return tuple(out)

    n = 1
    for size in shape:
        n *= size
    el = torch.empty((), dtype=dtype).element_size()
    return SimpleNamespace(
        device=torch.device("cuda", 0),
        dtype=dtype,
        shape=shape,
        ndim=len(shape),
        stride=strides,
        is_contiguous=lambda: True,
        numel=lambda: n,
        element_size=lambda: el,
        nbytes=n * el,
        data_ptr=lambda: ptr,
    )


def _make_dcp_channel(*, block_limit_override: int = 0, channels: int = 1):
    from b12x.comm.pcie import pcie_dcp_a2a

    ch = object.__new__(pcie_dcp_a2a.PCIeDCPA2A)
    ch.device = torch.device("cuda", 0)
    ch.world_size = 2
    ch.rank = 0
    ch.max_batch_size = 8
    ch.total_heads = 16
    ch.heads_per_rank = 8
    ch.head_dim = 64
    ch.query_head_dim = 64
    ch._slot_bytes = 4096
    ch._signal_ptrs = (0, 0)
    ch._threads_override = 0
    ch._block_limit_override = block_limit_override
    ch._max_concurrent_channels = channels
    return ch


def test_t086_dcp_a2a_residency_gate_tracks_launched_grid(monkeypatch):
    from b12x.comm.pcie import _dcp_preparation, pcie_dcp_a2a, pcie_oneshot
    from b12x.preparation import FrozenMapping

    failures: list[str] = []
    dev = torch.device("cuda", 0)
    visible_sms = {"value": 36}

    monkeypatch.delenv("B12X_PCIE_TEST_VISIBLE_SM_COUNT", raising=False)
    monkeypatch.delenv("B12X_PCIE_DCP_BLOCK_LIMIT", raising=False)
    monkeypatch.setattr(
        pcie_oneshot, "get_visible_sm_count", lambda _dev: visible_sms["value"]
    )

    # 1. Resident block capacity derived from visible SMs, capped at _MAX_BLOCKS=64.
    if not hasattr(pcie_dcp_a2a, "_resident_block_capacity"):
        failures.append(
            "PCIe DCP A2A lacks resident-capacity derivation helper "
            "(_resident_block_capacity) from #553"
        )
    else:
        visible_sms["value"] = 36
        got = pcie_dcp_a2a._resident_block_capacity(dev)
        if got != 36:
            failures.append(f"_resident_block_capacity(36 SMs)={got}, expected 36")
        got = pcie_dcp_a2a._resident_block_capacity(dev, max_concurrent_channels=2)
        if got != 18:
            failures.append(
                f"_resident_block_capacity(36 SMs, channels=2)={got}, expected 18"
            )
        visible_sms["value"] = 12
        got = pcie_dcp_a2a._resident_block_capacity(dev)
        if got != 12:
            failures.append(f"_resident_block_capacity(12 SMs)={got}, expected 12")
        visible_sms["value"] = 148
        got = pcie_dcp_a2a._resident_block_capacity(dev)
        if got != pcie_dcp_a2a._MAX_BLOCKS:
            failures.append(
                f"_resident_block_capacity(148 SMs)={got}, expected "
                f"{pcie_dcp_a2a._MAX_BLOCKS}"
            )

    # 2. Construction residency gate checks explicit block_limit only.
    if not hasattr(pcie_dcp_a2a, "_construction_required_sms"):
        failures.append(
            "PCIe DCP A2A lacks _construction_required_sms(block_limit, channels) "
            "from #553; construction still demands static 64 blocks"
        )
    else:
        for kwargs, expected in (
            ({}, 1),
            ({"block_limit": 16}, 16),
            ({"block_limit": 16, "max_concurrent_channels": 2}, 32),
            ({"block_limit": 24, "max_concurrent_channels": 2}, 48),
            ({"block_limit": 100}, pcie_dcp_a2a._MAX_BLOCKS),
        ):
            try:
                got = pcie_dcp_a2a._construction_required_sms(**kwargs)
            except Exception as exc:
                failures.append(
                    f"_construction_required_sms({kwargs}) raised {type(exc).__name__}: {exc}"
                )
            else:
                if got != expected:
                    failures.append(
                        f"_construction_required_sms({kwargs})={got}, expected {expected}"
                    )

        visible_sms["value"] = 36
        # Default unpinned channel and 2-channel block_limit=16 pool must fit 36 SMs.
        for owner, kwargs in (
            ("PCIe DCP A2A", {}),
            ("PCIe DCP A2A pool", {"block_limit": 16, "max_concurrent_channels": 2}),
        ):
            try:
                required = pcie_dcp_a2a._construction_required_sms(**kwargs)
                pcie_oneshot._require_full_grid_residency(
                    owner=owner,
                    required_sms=required,
                    device=dev,
                    exchange_group=None,
                )
            except Exception as exc:
                failures.append(
                    f"{owner} {kwargs} rejected on 36 visible SMs: "
                    f"{type(exc).__name__}: {exc}"
                )
        try:
            required = pcie_dcp_a2a._construction_required_sms(
                block_limit=24, max_concurrent_channels=2
            )
            pcie_oneshot._require_full_grid_residency(
                owner="PCIe DCP A2A pool",
                required_sms=required,
                device=dev,
                exchange_group=None,
            )
        except RuntimeError as exc:
            if "48" not in str(exc) or "36" not in str(exc):
                failures.append(
                    f"explicit 2x24-block pool error should name 48 and 36 SMs, got: {exc}"
                )
        except Exception as exc:
            failures.append(
                f"2x24-block pool raised {type(exc).__name__}: {exc}, expected RuntimeError"
            )
        else:
            failures.append("2x24-block pool was accepted on 36 visible SMs")

    # 3. _resolve_launch_config clamps unpinned grids and rejects oversized overrides.
    def check_resolve(ch, threads, block_limit, expected, *, explicit=False):
        kwargs = {"threads": threads, "block_limit": block_limit}
        if explicit:
            kwargs["explicit_block_limit"] = True
        try:
            got = ch._resolve_launch_config(**kwargs)
        except Exception as exc:
            failures.append(
                f"_resolve_launch_config({kwargs}) raised {type(exc).__name__}: {exc}"
            )
            return
        if expected is not None and got != expected:
            failures.append(
                f"_resolve_launch_config({kwargs})={got}, expected {expected}"
            )

    def expect_resolve_value_error(ch, kwargs, needles):
        try:
            got = ch._resolve_launch_config(**kwargs)
        except ValueError as exc:
            text = str(exc)
            missing = [n for n in needles if n not in text]
            if missing:
                failures.append(
                    f"_resolve_launch_config({kwargs}) error lacks {missing}: {exc}"
                )
        except Exception as exc:
            failures.append(
                f"_resolve_launch_config({kwargs}) raised {type(exc).__name__}, "
                f"expected ValueError: {exc}"
            )
        else:
            failures.append(
                f"_resolve_launch_config({kwargs}) returned {got}, expected ValueError "
                f"naming {needles}"
            )

    visible_sms["value"] = 36
    ch36 = _make_dcp_channel()
    check_resolve(ch36, 256, 16, (256, 16))
    check_resolve(ch36, 256, 64, (256, 36))
    expect_resolve_value_error(
        ch36,
        {"threads": 256, "block_limit": 48, "explicit_block_limit": True},
        ("block_limit=48", "36"),
    )
    ch36_override = _make_dcp_channel(block_limit_override=48)
    expect_resolve_value_error(
        ch36_override,
        {"threads": 256, "block_limit": 16},
        ("48", "36"),
    )
    ch36_pool = _make_dcp_channel(channels=2)
    check_resolve(ch36_pool, 256, 16, (256, 16))
    check_resolve(ch36_pool, 256, 32, (256, 18))
    expect_resolve_value_error(
        ch36_pool,
        {"threads": 256, "block_limit": 24, "explicit_block_limit": True},
        ("block_limit=24", "18"),
    )

    visible_sms["value"] = 12
    ch12 = _make_dcp_channel()
    check_resolve(ch12, 256, 16, (256, 12))
    expect_resolve_value_error(
        ch12,
        {"threads": 256, "block_limit": 16, "explicit_block_limit": True},
        ("block_limit=16", "12"),
    )

    visible_sms["value"] = 148
    ch148 = _make_dcp_channel()
    check_resolve(ch148, 256, 64, (256, 64))
    expect_resolve_value_error(
        ch148,
        {"threads": 256, "block_limit": 65},
        ("block_limit must be in [1, 64]",),
    )

    # 4. _dcp_preparation honors explicit block_limit and rejects oversized overrides.
    visible_sms["value"] = 12
    h_out = _fake_tensor((1, 8, 64), torch.bfloat16, 0x100000)
    h_lse = _fake_tensor((1, 8), torch.float32, 0x110000)
    try:
        q_default = _dcp_preparation.query_from_runtime(
            ch12,
            surface="DcpAllToAll.lse_reduce_scatter",
            call={"partial_output": h_out, "partial_lse": h_lse},
        )
        got_block = q_default.call.get("block_limit")
        if got_block != 12:
            failures.append(
                f"_dcp_preparation default block_limit={got_block!r} on 12-SM slice, "
                "expected clamped 12"
            )
    except Exception as exc:
        failures.append(
            f"_dcp_preparation.query_from_runtime default raised "
            f"{type(exc).__name__}: {exc}"
        )
    try:
        _dcp_preparation.query_from_runtime(
            ch12,
            surface="DcpAllToAll.lse_reduce_scatter",
            call={
                "partial_output": h_out,
                "partial_lse": h_lse,
                "block_limit": 16,
            },
        )
    except ValueError as exc:
        if "block_limit=16" not in str(exc) or "12" not in str(exc):
            failures.append(
                f"_dcp_preparation oversized block_limit error lacks 16/12: {exc}"
            )
    except Exception as exc:
        failures.append(
            f"_dcp_preparation oversized block_limit raised {type(exc).__name__}: {exc}"
        )
    else:
        failures.append(
            "_dcp_preparation accepted explicit block_limit=16 on 12-SM slice"
        )

    # 5. Static source contract: pool no longer multiplies static DCP_A2A_REQUIRED_SMS.
    src = open(pcie_dcp_a2a.__file__, encoding="utf-8").read()
    if "required_sms=(DCP_A2A_REQUIRED_SMS * self.max_concurrent_channels)" in src:
        failures.append(
            "PCIeDCPA2APool still gates construction on "
            "DCP_A2A_REQUIRED_SMS * max_concurrent_channels"
        )

    # 6. Cross-rank collective contract includes resident capacity + block_limit override.
    visible_sms["value"] = 188
    monkeypatch.setattr(pcie_dcp_a2a.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dcp_a2a.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        pcie_dcp_a2a,
        "_run_collective_preallocation_setup",
        lambda **kwargs: kwargs["setup"](),
    )
    monkeypatch.setattr(pcie_dcp_a2a, "_cuda_device_index", lambda _d: 0)

    class _FakeIPC:
        def cudaSetDevice(self, _dev: int) -> None:
            pass

    monkeypatch.setattr(pcie_dcp_a2a, "CudaRTLibrary", _FakeIPC)
    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        classmethod(
            lambda cls, *args, **kwargs: (_ for _ in ()).throw(
                StopIteration("stop before IPC allocation")
            )
        ),
    )

    def capture_contract(**kwargs):
        captured: list[object] = []

        def record(local, _group):
            if local != ():
                captured.append(local)
            return [local, local]

        with monkeypatch.context() as ctx:
            ctx.setattr(pcie_oneshot, "_broadcast_gather_object", record)
            try:
                pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
                    exchange_group=object(),
                    device=dev,
                    max_batch_size=8,
                    total_heads=16,
                    head_dim=64,
                    **kwargs,
                )
            except StopIteration:
                pass
            except Exception as exc:
                failures.append(
                    f"from_exchange_group({kwargs}) raised {type(exc).__name__}: {exc}"
                )
                return None
        if len(captured) != 1:
            failures.append(
                f"from_exchange_group({kwargs}) exchanged {len(captured)} contract "
                "tuples, expected 1"
            )
            return None
        return captured[0]

    c_unpinned = capture_contract()
    c_pinned = capture_contract(block_limit=16)
    if c_unpinned is not None and c_pinned is not None:
        if c_unpinned == c_pinned:
            failures.append(
                "cross-rank DCP contract tuple is identical for block_limit=None and "
                f"block_limit=16: {c_unpinned!r}; overrides are not validated across ranks"
            )
        # Mismatched override across ranks must be rejected with coordinated error.
        peer_contract = {"value": c_pinned}

        def record_mismatch(local, _group):
            if local == () or peer_contract["value"] is None:
                return [local, local]
            return [local, peer_contract["value"]]

        with monkeypatch.context() as ctx:
            ctx.setattr(pcie_oneshot, "_broadcast_gather_object", record_mismatch)
            try:
                pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
                    exchange_group=object(),
                    device=dev,
                    max_batch_size=8,
                    total_heads=16,
                    head_dim=64,
                )
            except RuntimeError as exc:
                if "contract differs across ranks" not in str(exc):
                    failures.append(
                        f"mismatched block_limit error unexpected: {exc}"
                    )
            except StopIteration:
                failures.append(
                    "mismatched block_limit overrides were not rejected before IPC "
                    "allocation (contract tuple does not include the override)"
                )
            except Exception as exc:
                failures.append(
                    f"mismatched block_limit raised {type(exc).__name__}: {exc}"
                )
            else:
                failures.append(
                    "mismatched block_limit overrides were not rejected across ranks"
                )

    assert not failures, "\n".join(failures)
