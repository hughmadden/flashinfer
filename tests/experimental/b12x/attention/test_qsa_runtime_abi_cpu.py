"""CPU contract tests for QSA prepared runtime ABI validation."""

from __future__ import annotations

import ast
from pathlib import Path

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
