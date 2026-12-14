"""Per-row MLA lengths must govern even the first empty-split decision."""

import math
import multiprocessing
import os
import re

import pytest
import torch

from b12x.attention import compressed_sparse_mla as mla
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall


def _case(device, heads, rows, indexed, *, v4=False, direct_device=None):
    # Decode and speculative verification share a 128-entry sliding window.
    # Draft rows can also address the staged block itself.
    page = 128 if rows == 1 else 136
    width = 128 if indexed or rows == 1 else page
    extra = 512 if indexed else 0
    q = torch.zeros((rows, heads, 512), device=device, dtype=torch.bfloat16)
    run = dict(
        swa_k_cache=torch.empty(
            (1, page * (584 if v4 else 528)), device=device, dtype=torch.uint8
        ),
        attn_sink=torch.zeros(heads, device=device),
        out=torch.empty_like(q),
        return_lse=True,
        lse_scale="natural",
    )
    if indexed:
        run["indexed_k_cache"] = torch.empty(
            (9, 64 * (584 if v4 else 288)), device=device, dtype=torch.uint8
        )
    caps = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width + extra,
        swa_width=width,
        indexed_width=extra,
        max_page_table_width=8,
        swa_page_size=page,
        indexed_page_size=64,
        cache_format="deepseek_v4" if v4 else "deepseek_v41",
        mode="decode",
        decode_row_capacity=rows,
        compute_mode="auto" if heads == 8 else "bf16",
    )
    invocation = mla.invocation_from_tensors(q=q, **run)
    plan = mla.plan(caps, invocation=invocation)
    if direct_device is not None:
        (direct,) = (
            c
            for _, c in plan.contract.choices(plan.query, direct_device)
            if c.v41_compute_mode == "bf16" and c.max_chunks_per_row == 1
        )
        plan = mla.plan(caps, invocation=invocation, override=direct)
    return plan, q, run


def _compile_decode(sm89):
    from b12x._lib import compile_pool
    from b12x.attention._shared.mla import kernel
    from b12x.attention.compressed_sparse_mla import _preparation

    cap, sms, heads = ((8, 9), 114, 8) if sm89 else ((12, 0), 188, 16)
    activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
    compile_pool._initialize_worker(
        0, cap, "offline", "offline", sms, 101376, 102400, activity
    )
    identity = DeviceIdentity("nvidia", cap, sms, "offline")
    cases = [(1, False, False), (8, True, False)]
    if sm89:
        cases.append((32, True, True))  # unmapped dual-cache entry
    for rows, indexed, v4 in cases:
        plan, _, _ = _case("cpu", heads, rows, indexed, v4=v4)
        config = plan.contract.configure(plan.query, device=identity).default
        if not v4:
            assert config.v41_compute_mode == "bf16"
        programs = _preparation.compile_compressed_sparse_mla(
            plan.contract.encode_query(plan.query),
            plan.contract.encode_config(config),
            0,
        )
        assert programs.launch.vector_q and not programs.launch.direct_output
        assert kernel.LAST_DECODE_PLAN["per_token_len"]


@pytest.mark.parametrize("arch", ["sm_89", "sm_120a"])
def test_per_token_split_prologue(tmp_path, monkeypatch, arch):
    # The offline compiler replaces the CUDA runtime interface process-wide.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "objects"))
    monkeypatch.setenv("CUTE_DSL_ARCH", arch)
    monkeypatch.setenv("CUTE_DSL_KEEP_PTX", "1")
    monkeypatch.setenv("CUTE_DSL_DUMP_DIR", str(tmp_path))
    monkeypatch.delenv("B12X_SM89_MLA_DECODE_W11D", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "1")
    sm89 = arch == "sm_89"
    worker = multiprocessing.get_context("spawn").Process(
        target=_compile_decode, args=(sm89,)
    )
    worker.start()
    worker.join(timeout=180)
    if worker.is_alive():
        worker.kill()
        worker.join()
        pytest.fail(f"offline {arch} compilation timed out")
    assert worker.exitcode == 0
    entries = {"pertok": 1, "mapped_extra_pertok": 2}
    if sm89:
        entries["extra_pertok"] = 2
    for entry, count in entries.items():
        (path,) = tmp_path.glob(f"*call_{entry}_*.ptx")
        ptx = path.read_text()
        assert f".target {arch}" in ptx
        # Split output has no sink load. Only the int32 row lengths may be
        # read before the early exit on Ada, or immediately after PDL wait.
        prologue = ptx[: ptx.index("exit;")]
        if sm89:
            assert "griddepcontrol" not in ptx and "mbarrier.init" not in prologue
        else:
            assert prologue.index("griddepcontrol.wait") < prologue.index("ld.global")
        loads = re.findall(r"ld\.global\.[bsu]32\b", prologue)
        assert len(loads) == count, entry
        assert "mma.sync" in ptx
        if sm89:
            # The loads must dominate the first decision, not merely the exit.
            assert prologue.rindex("ld.global") < prologue.index("bra")


def _inputs(q, run):
    rows = len(q)

    def ids(width):
        return torch.arange(width, device=q.device, dtype=torch.int32).repeat(rows, 1)

    # Exact unit E4M3 payloads, UE8M0 scale 1. Keep even masked IDs valid:
    # a missing length check must not pass just because of negative padding.
    swa = run["swa_k_cache"].view(-1, 528)
    swa[:, :512].fill_(0x38)
    swa[:, 512:].fill_(127)
    bind = dict(q=q, swa_indices=ids(128), swa_lengths=ids(1).flatten())
    if "indexed_k_cache" in run:
        # E2M1 pairs at E4M3 scale 1. Pages 1..8 have one +1 at page 8
        # slot 0. Only interior probes use page 0: a 16-token +1 stripe
        # keeps even their deepest swap well above BF16 tolerance.
        extra = run["indexed_k_cache"].view(-1, 288)
        extra[:, :256].fill_(0xAA)
        extra[:, 256:].fill_(0x38)
        extra[8 * 64, :256].fill_(0x22)
        extra[:16, :256].fill_(0x22)
        bind.update(
            indexed_indices=ids(512),
            indexed_lengths=ids(1).flatten(),
            indexed_page_table=ids(8) + 1,
        )
    return bind


def _row_swaps(bind):
    # Two opposite extra-only units, one empty row, then five cuts 16 tokens
    # into successive interior pages. Expected +1 counts never read the map.
    main = [0] * 8
    extra = [1, 1, 0, 80, 144, 208, 272, 336]
    bind["swa_lengths"].zero_()
    bind["indexed_lengths"].copy_(torch.tensor(extra, dtype=torch.int32))
    forward = torch.arange(1, 9, dtype=torch.int32)
    table = forward.repeat(8, 1)
    table[0] = table[0].flip(0)
    for col in range(1, 6):
        table[col + 2, col] = 0
    pages = bind["indexed_page_table"]
    pages.copy_(table)
    yield main, extra, [1, 0, 0, 16, 16, 16, 16, 16]

    table[:2] = table[:2].flip(0)  # Change only the two unit rows.
    pages.copy_(table)
    yield main, extra, [0, 1, 0, 16, 16, 16, 16, 16]

    for col in range(1, 6):  # Move each stripe just past its cut, not the endpoints.
        table[col + 2, [col, col + 1]] = table[col + 2, [col + 1, col]]
    pages.copy_(table)
    moved = [0, 1, 0, 0, 0, 0, 0, 0]
    yield main, extra, moved

    # Forward unit, fixed map and lengths. Within the page 1 -> 8 -> 1
    # contrast, isolate page 8 offsets 0 -> 1 -> 0 at list position zero.
    for logical, positive in ((448, 1), (449, 0), (448, 1), (0, 0)):
        bind["indexed_indices"][0, 0] = logical
        yield main, extra, [positive, *moved[1:]]

    # Give every column its own cut, including 400 in column 6. An alias
    # need not swap back: in its witness row the stripe simply disappears.
    table.copy_(forward)
    table.fill_diagonal_(0)
    extra = [64 * col + 16 for col in range(8)]
    bind["indexed_lengths"].copy_(torch.tensor(extra, dtype=torch.int32))
    pages.copy_(table)
    yield main, extra, [16] * 8


def _stages(bind):
    # Same buffers throughout. Capture at full width; replay with changed
    # lengths, including an extra-only row, then isolate map and ID changes.
    if "indexed_lengths" in bind:
        full = ([128] * 8, [512] * 8, True)
        ragged = ([0, 1, 0, 1, 2, 64, 65, 127], [0, 0, 1, 65, 1, 63, 64, 511], True)
        stages = [full, ragged, (*ragged[:2], False), full]
    else:
        stages = [([n], [0], False) for n in (128, 1, 0, 128)]
    for main, extra, reverse in stages:
        bind["swa_lengths"].copy_(torch.tensor(main, dtype=torch.int32))
        if "indexed_lengths" in bind:
            bind["indexed_lengths"].copy_(torch.tensor(extra, dtype=torch.int32))
            table = torch.arange(1, 9, dtype=torch.int32)
            bind["indexed_page_table"].copy_(table.flip(0) if reverse else table)
        start = 0 if reverse else 7 * 64
        yield main, extra, [int(b > start) for b in extra]
        if "indexed_lengths" in bind and not reverse:
            yield from _row_swaps(bind)


def _check(stage, output, lse):
    main, extra, positives = stage
    reference = not output.is_cuda
    output, lse = output.cpu(), lse.cpu()
    assert output.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert output.shape == (len(main), lse.shape[1], 512)
    assert lse.shape == (len(main), output.shape[1]) and output.shape[1] in (8, 16)
    for i, (a, b) in enumerate(zip(main, extra, strict=True)):
        # Zero query, zero sink: all logits are equal, including the sink.
        value = (a - b + 2 * positives[i]) / (1 + a + b)
        torch.testing.assert_close(
            output[i],
            torch.full_like(output[i], value),
            atol=0 if reference or a + b <= 1 else 0.004,
            rtol=0,
        )
        torch.testing.assert_close(
            lse[i],
            torch.full_like(lse[i], math.log1p(a + b)),
            atol=2e-5 if a + b else 0,
            rtol=0,
        )


@pytest.mark.parametrize(
    "indexed,heads,direct",
    [
        (False, 8, True),
        (True, 8, True),
        (True, 8, False),
        (True, 16, True),
        (True, 16, False),
    ],
)
def test_unit_sink_oracle(indexed, heads, direct):
    from b12x.attention._shared.mla.compressed_reference import (
        compressed_sparse_mla_reference,
    )

    cap, sms = ((8, 9), 114) if heads == 8 else ((12, 0), 188)
    identity = DeviceIdentity("nvidia", cap, sms, "offline")
    plan, q, run = _case(
        "cpu",
        heads,
        8 if indexed else 1,
        indexed,
        direct_device=identity if direct else None,
    )
    if direct:
        assert plan.override.max_chunks_per_row == 1
    else:
        config = plan.contract.configure(plan.query, device=identity).default
        assert config.max_chunks_per_row > 1
    bind = _inputs(q, run)

    def read(table, *, positional=False, positional_offset=False):
        kwargs = {}
        if indexed:
            ids = bind["indexed_indices"].long()
            positions = torch.arange(ids.shape[1]).expand_as(ids)
            pages = table.gather(1, (positions if positional else ids) // 64)
            offsets = positions if positional or positional_offset else ids
            kwargs.update(
                extra_k_cache=run["indexed_k_cache"],
                extra_indices=pages * 64 + offsets % 64,
                extra_topk_lengths=bind["indexed_lengths"],
                extra_page_size=64,
            )
        return compressed_sparse_mla_reference(
            q,
            run["swa_k_cache"],
            bind["swa_indices"],
            bind["swa_lengths"],
            cache_format="deepseek_v41",
            swa_page_size=136 if indexed else 128,
            attn_sink=run["attn_sink"],
            sm_scale=512**-0.5,
            return_lse=True,
            **kwargs,
        )

    table = bind.get("indexed_page_table")
    checked_alias = False
    unit_trace = []
    for stage in _stages(bind):
        out, lse = read(table)
        _check(stage, out, lse)
        with pytest.raises(AssertionError):
            _check(stage, out, torch.full_like(lse, torch.nan))
        with pytest.raises(AssertionError):
            _check(stage, torch.full_like(out, torch.nan), lse)
        if indexed and stage[0][0] == 0:
            with pytest.raises(AssertionError):
                _check(stage, *read(table.flip(1)))
        if indexed and stage[1][0] == 1:
            logical = int(bind["indexed_indices"][0, 0])
            unit_trace.append((logical, float(out[0, 0, 0])))
            assert (lse[0] == math.log(2)).all()
            if logical:
                # 448 exposes using list position for the ID. At 449, use
                # the right page but substitute only the positional offset.
                wrong, same_lse = read(
                    table, positional=logical == 448, positional_offset=logical == 449
                )
                expected = 0.5 if logical == 448 else -0.5
                assert (out[0] == expected).all() and (wrong[0] == -expected).all()
                assert torch.equal(same_lse, lse)
                with pytest.raises(AssertionError):
                    _check(stage, wrong, same_lse)
                wrong_lse = lse.clone()
                wrong_lse[0] = math.log(3)  # An extra token, same output.
                with pytest.raises(AssertionError):
                    _check(stage, out, wrong_lse)
            with pytest.raises(AssertionError):
                _check(stage, *read(table[:1].expand_as(table)))
            for col in range(1, 6):
                wrong = table.clone()
                wrong[:, col : col + 2] = table[:, col : col + 2].flip(1)
                with pytest.raises(AssertionError):
                    _check(stage, *read(wrong))
        if indexed and stage[1][6] == 400:
            wrong = table.clone()
            wrong[:, 6] = table[:, 5]  # Not a permutation.
            aliased, same_lse = read(wrong)
            assert (out[6] == -368 / 401).all() and (aliased[6] == -400 / 401).all()
            assert torch.equal(same_lse, lse)
            with pytest.raises(AssertionError):
                _check(stage, aliased, lse)
            checked_alias = True
    assert checked_alias == indexed
    if indexed:
        assert unit_trace[-5:] == [
            (0, -0.5),
            (448, 0.5),
            (449, -0.5),
            (448, 0.5),
            (0, -0.5),
        ]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_unit_sink_graph_replay(direct, indexed, monkeypatch):
    """Opt in with B12X_TEST_MLA_LENGTH_REPLAY=sm_89 or sm_120a on that device."""
    arch = os.environ.get("B12X_TEST_MLA_LENGTH_REPLAY")
    if not arch:
        pytest.skip("requires explicit MLA device replay opt-in")
    assert arch in ("sm_89", "sm_120a") and torch.cuda.is_available()
    device = torch.device("cuda", torch.cuda.current_device())
    ada = arch == "sm_89"
    assert torch.cuda.get_device_capability(device) == ((8, 9) if ada else (12, 0))
    monkeypatch.delenv("B12X_SM89_MLA_DECODE_W11D", raising=False)
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    from b12x.attention._shared.mla import kernel

    assert kernel._sm89_mla_decode_w11d_enabled() == ada
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        plan, q, run = _case(
            device,
            8 if ada else 16,
            8 if indexed else 1,
            indexed,
            direct_device=session.device.identity if direct else None,
        )
        bind = _inputs(q, run)
        run["sm_scale"] = 512**-0.5
        stages = _stages(bind)
        full = next(stages)

        def scratch(owner):
            (spec,) = owner.scratch_specs()
            return torch.empty(spec.shape, device=device, dtype=spec.dtype)

        def prime(state):
            trial = state.bind_for_preparation(scratch=scratch(state), **bind)
            return PreparedCall(
                run=lambda: state.run(trial, **run), output=run["out"], owners=(trial,)
            )

        session.prepare((plan.request(name="mla-lengths", prepare_call=prime),))
        assert plan.selection.config.v41_compute_mode == "bf16"
        assert not plan.selection.config.single_pass
        binding = mla.bind(plan, scratch=scratch(plan), **bind)
        launch = binding.plan.prepared.state.launch
        assert launch.direct_output is direct
        if direct:
            assert launch.num_splits == 1 and launch.merge_program is None
        else:
            assert launch.num_splits > 1 and launch.merge_program is not None

        def poison():
            run["out"].fill_(torch.nan)
            binding.scratch.final_lse.fill_(torch.nan)
            if not direct:
                binding.scratch.tmp_output.fill_(torch.nan)
                binding.scratch.tmp_lse.fill_(torch.nan)

        poison()
        _check(full, *mla.run(binding=binding, **run))
        assert kernel.LAST_DECODE_PLAN["per_token_len"]
        assert kernel.LAST_DECODE_PLAN["direct_output"] == direct
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output, lse = mla.run(binding=binding, **run)
        for stage in stages:
            poison()
            lse.fill_(torch.nan)
            graph.replay()
            _check(stage, output, lse)
