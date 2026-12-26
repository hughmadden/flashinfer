"""CPU contract tests for QSA prepared runtime ABI validation."""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import b12x.attention.qsa._contract as qsa_contract
from b12x.attention import qsa


def _caps(**overrides: object) -> qsa.Caps:
    values: dict[str, object] = {
        "device": "cuda:0",
        "max_batch": 2,
        "max_raw_state_slots": 3,
        "max_q_rows": 2,
        "max_seq_len": 64,
        "num_main_cache_pages": 4,
        "num_compressed_cache_pages": 4,
        "main_page_size": 32,
        "compressed_page_size": 8,
        "q_heads": 6,
        "kv_heads": 1,
        "head_dim": 256,
        "index_heads": 1,
        "index_kv_heads": 1,
        "index_head_dim": 128,
        "index_rotary_dim": 64,
        "compress_ratio": 4,
        "budget": 2048,
    }
    values.update(overrides)
    return qsa.Caps(**values)


def _expected(caps: qsa.Caps):
    return qsa_contract.FrozenMapping(
        {"operands": qsa_contract._canonical_abi(caps)}
    )


def _attention_operands(caps: qsa.Caps):
    req = caps.cache_requirements
    operands = {
        "request_ids": torch.empty((caps.max_q_rows,), dtype=torch.int64),
        "main_k_cache": torch.empty(
            (caps.num_main_cache_pages, *req.main_k_page_shape),
            dtype=caps.kv_dtype,
        ),
        "main_v_cache": torch.empty(
            (caps.num_main_cache_pages, *req.main_v_page_shape),
            dtype=caps.kv_dtype,
        ),
        "main_block_table": torch.empty(
            (caps.max_batch, caps.main_table_width), dtype=torch.int32
        ),
    }
    if caps.kv_format in qsa_contract._NVFP4_KV_FORMATS:
        operands["main_k_scales"] = torch.empty(
            (caps.num_main_cache_pages, *req.main_k_scale_page_shape),
            dtype=torch.uint8,
        )
        operands["main_v_scales"] = torch.empty(
            (caps.num_main_cache_pages, *req.main_v_scale_page_shape),
            dtype=torch.uint8,
        )
    return operands


def test_require_attention_abi_validates_request_ids_and_kv_cache() -> None:
    caps = _caps()
    expected = _expected(caps)
    operands = _attention_operands(caps)
    qsa_contract._require_attention_abi(expected, caps, **operands)

    with pytest.raises(ValueError, match="request_ids ABI"):
        qsa_contract._require_attention_abi(
            expected,
            caps,
            **{**operands, "request_ids": operands["request_ids"].to(torch.int32)},
        )
    with pytest.raises(ValueError, match="main_k_cache ABI"):
        qsa_contract._require_attention_abi(
            expected,
            caps,
            **{
                **operands,
                "main_k_cache": torch.empty(
                    (*operands["main_k_cache"].shape[:-1], 128),
                    dtype=caps.kv_dtype,
                )[..., ::2],
            },
        )
    with pytest.raises(ValueError, match="main_v_cache ABI"):
        qsa_contract._require_attention_abi(
            expected,
            caps,
            **{
                **operands,
                "main_v_cache": operands["main_v_cache"].to(torch.float16),
            },
        )
    with pytest.raises(ValueError, match="main_block_table ABI"):
        qsa_contract._require_attention_abi(
            expected,
            caps,
            **{
                **operands,
                "main_block_table": operands["main_block_table"].to(torch.int64),
            },
        )


def test_require_attention_abi_validates_nvfp4_scales() -> None:
    caps = _caps(kv_format="nvfp4_4o6k")
    expected = _expected(caps)
    operands = _attention_operands(caps)
    qsa_contract._require_attention_abi(expected, caps, **operands)

    with pytest.raises(ValueError, match="requires main_k_scales and main_v_scales"):
        qsa_contract._require_attention_abi(
            expected,
            caps,
            **{k: v for k, v in operands.items() if k != "main_k_scales"},
        )
    with pytest.raises(ValueError, match="main_k_scales ABI"):
        qsa_contract._require_attention_abi(
            expected,
            caps,
            **{
                **operands,
                "main_k_scales": operands["main_k_scales"].to(torch.int16),
            },
        )
    with pytest.raises(ValueError, match="only valid for NVFP4"):
        qsa_contract._require_attention_abi(
            _expected(_caps()),
            _caps(),
            **{
                **_attention_operands(_caps()),
                "main_k_scales": operands["main_k_scales"],
                "main_v_scales": operands["main_v_scales"],
            },
        )


def _calls_in_function(source: str, function: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    node = next(
        item
        for item in ast.walk(tree)
        if isinstance(item, ast.FunctionDef) and item.name == function
    )
    calls: list[tuple[int, str]] = []
    for item in ast.walk(node):
        if isinstance(item, ast.Call):
            target = item.func
            if isinstance(target, ast.Name):
                calls.append((item.lineno, target.id))
            elif isinstance(target, ast.Attribute):
                calls.append((item.lineno, target.attr))
    return calls


def test_qsa_runtime_call_sites_check_attention_abi() -> None:
    source = Path(qsa_contract.__file__).read_text()
    expected_order = {
        "run": ("_require_attention_abi", "prepare_selection"),
        "attend_reuse": ("_require_attention_abi", "prepare_selection"),
        "_qsa_attention_op": ("_require_attention_abi", "launch_sparse_paged_gqa"),
        "_run_attention": ("_require_attention_abi", "_qsa_attention_op"),
    }
    for function, (abi_call, next_call) in expected_order.items():
        calls = sorted(_calls_in_function(source, function))
        abi_lines = [line for line, name in calls if name == abi_call]
        assert abi_lines, f"{function} does not check the prepared attention ABI"
        next_lines = [
            line
            for line, name in calls
            if name == next_call and line > abi_lines[0]
        ]
        assert next_lines, f"{function} does not check the ABI before {next_call}"
        if function in ("run", "attend_reuse"):
            compiled_checks = [
                line for line, name in calls if name == "_validate_attention_abi_op"
            ]
            assert compiled_checks, (
                f"{function} does not validate the ABI on the compiled path"
            )
            assert all(
                any(line < next_line for next_line in next_lines)
                for line in compiled_checks
            ), f"{function} validates the ABI after {next_call}"


def _attention_abi_state(caps, expected):
    state = object.__new__(qsa_contract._MaterializedPlan)
    object.__setattr__(state, "caps", caps)
    object.__setattr__(state, "abi", expected)
    return state


def test_compiled_attention_abi_op_rejects_wrong_operands(monkeypatch) -> None:
    caps = _caps()
    expected = _expected(caps)
    operands = _attention_operands(caps)
    state = _attention_abi_state(caps, expected)
    monkeypatch.setattr(qsa_contract, "plan_from_handle", lambda _handle: None)
    monkeypatch.setattr(
        qsa_contract, "require_prepared", lambda *_args, **_kwargs: state
    )
    scratch = torch.empty(16, dtype=torch.uint8)

    bad_request_ids = operands["request_ids"].to(torch.int32)
    with pytest.raises(ValueError, match="request_ids ABI"):
        qsa_contract._validate_attention_abi_op._init_fn(
            plan_handle=0,
            request_ids=bad_request_ids,
            main_k_cache=operands["main_k_cache"],
            main_v_cache=operands["main_v_cache"],
            main_block_table=operands["main_block_table"],
            main_k_scales=None,
            main_v_scales=None,
            scratch=scratch,
        )
    with pytest.raises(ValueError, match="main_k_cache ABI"):
        qsa_contract._validate_attention_abi_op._init_fn(
            plan_handle=0,
            request_ids=operands["request_ids"],
            main_k_cache=operands["main_k_cache"].to(torch.float16),
            main_v_cache=operands["main_v_cache"],
            main_block_table=operands["main_block_table"],
            main_k_scales=None,
            main_v_scales=None,
            scratch=scratch,
        )
    with pytest.raises(ValueError, match="main_block_table ABI"):
        qsa_contract._validate_attention_abi_op._init_fn(
            plan_handle=0,
            request_ids=operands["request_ids"],
            main_k_cache=operands["main_k_cache"],
            main_v_cache=operands["main_v_cache"],
            main_block_table=operands["main_block_table"].to(torch.int64),
            main_k_scales=None,
            main_v_scales=None,
            scratch=scratch,
        )


def _compiled_draft_binding(*, dcp_size: int, abi):
    caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_batch=1,
        max_q_rows=1,
        q_heads=2,
        head_dim=4,
        kv_format="bf16",
        dcp_size=dcp_size,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
        max_speculative_tokens=1,
        selection_width=8,
    )
    values = {field.name: None for field in fields(qsa_contract.Binding)}
    qsa_plan = object.__new__(qsa_contract.Plan)
    object.__setattr__(qsa_plan, "_handle", 0)
    output = torch.empty((1, 2, 4), dtype=torch.bfloat16)
    values.update(
        plan=qsa_plan,
        state=SimpleNamespace(caps=caps, abi=abi),
        output=output,
        scratch=torch.full((32,), 173, dtype=torch.uint8),
        main_k_cache=torch.empty((2, 2, 4), dtype=torch.bfloat16),
        main_v_cache=torch.empty((2, 2, 4), dtype=torch.bfloat16),
        main_block_table=torch.zeros((1, 2), dtype=torch.int32),
        main_k_scales=None,
        main_v_scales=None,
        draft_selection=SimpleNamespace(
            _storage=torch.empty(0, dtype=torch.uint8),
            plan=SimpleNamespace(max_source_rows=1, selection_width=8),
        ),
    )
    return qsa_contract.Binding(**values)


@pytest.mark.parametrize("path", ["run_reuse", "attend_reuse"])
def test_compiled_draft_paths_reject_abi_before_scratch_mutation(
    monkeypatch, path: str
) -> None:
    import torch.compiler

    from b12x.attention.qsa import _draft_selection

    caps = SimpleNamespace(kv_format="bf16")
    expected = qsa_contract.FrozenMapping(
        {
            "operands": qsa_contract.FrozenMapping(
                {
                    "request_ids": qsa_contract.FrozenMapping(
                        {"dtype": "int64", "strides": (1,)}
                    ),
                    "main_k_cache": qsa_contract.FrozenMapping(
                        {"dtype": "bfloat16", "strides": (8, 4, 1)}
                    ),
                    "main_v_cache": qsa_contract.FrozenMapping(
                        {"dtype": "bfloat16", "strides": (8, 4, 1)}
                    ),
                    "main_block_table": qsa_contract.FrozenMapping(
                        {"dtype": "int32", "strides": (2, 1)}
                    ),
                }
            )
        }
    )
    state = _attention_abi_state(caps, expected)
    binding = _compiled_draft_binding(
        dcp_size=2 if path == "attend_reuse" else 1, abi=expected
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(qsa_contract, "plan_from_handle", lambda _handle: None)
    monkeypatch.setattr(
        qsa_contract, "require_prepared", lambda *_args, **_kwargs: state
    )
    selection_calls = []
    monkeypatch.setattr(
        _draft_selection,
        "validate_buffers",
        lambda *args: selection_calls.append("validate_buffers"),
    )
    monkeypatch.setattr(
        _draft_selection,
        "prepare_selection",
        lambda *args: selection_calls.append("prepare_selection"),
    )
    monkeypatch.setattr(
        qsa_contract,
        "_run_attention",
        lambda active_binding, **_kwargs: active_binding.output[:1],
    )
    query = torch.empty((1, 2, 4), dtype=torch.bfloat16)
    request_ids = torch.zeros((1,), dtype=torch.int32)
    query_positions = torch.zeros((1,), dtype=torch.int64)
    source_rows = torch.zeros((1,), dtype=torch.int64)
    reuse = qsa_contract.DraftSelectionReuse(source_rows)
    before = binding.scratch.clone()

    with pytest.raises(ValueError, match="request_ids ABI"):
        if path == "run_reuse":
            qsa_contract.run(
                binding,
                query=query,
                request_ids=request_ids,
                query_positions=query_positions,
                reuse=reuse,
            )
        else:
            qsa_contract.attend_reuse(
                binding,
                query=query,
                request_ids=request_ids,
                query_positions=query_positions,
                reuse=reuse,
            )
    assert selection_calls == []
    assert torch.equal(binding.scratch, before)
