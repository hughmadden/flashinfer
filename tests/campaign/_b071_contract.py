"""Source-contract parser for DSF-B071 NaN-propagating BF16 saturation.

The review mutant ``selp.f32 $0, clamped, clamped, is_nan;`` keeps the
instruction mnemonics present while silently discarding NaN.  Parse the inline
PTX operands to check the predicate tests the original input ``$1`` and that
``selp`` selects ``$1`` (not ``clamped``) when that predicate is true.
"""

from __future__ import annotations

import ast
import re

_PTX_OPCODES = ("max.f32", "min.f32", "setp.nan.f32", "selp.f32")


def _extract_saturate_ptx(
    source_text: str, function_name: str = "_saturate_bf16_f32", source_name: str = "<source>"
) -> str:
    tree = ast.parse(source_text)
    function = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            function = node
            break
    if function is None:
        raise AssertionError(f"{function_name} not found in {source_name}")

    asm_blocks = [
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and ("selp.f32" in node.value or ".reg .f32 clamped" in node.value)
    ]
    if len(asm_blocks) != 1:
        raise AssertionError(
            f"expected exactly one inline PTX block in {function_name} "
            f"({source_name}), found {len(asm_blocks)}"
        )
    return asm_blocks[0]


def assert_saturate_bf16_nan_contract(
    source_text: str,
    *,
    function_name: str = "_saturate_bf16_f32",
    source_name: str = "<source>",
) -> None:
    """Verify predicate operands and selection order in the saturation PTX."""
    asm = _extract_saturate_ptx(source_text, function_name, source_name)
    parsed: dict[str, list[tuple[int, list[str]]]] = {op: [] for op in _PTX_OPCODES}
    for index, raw_line in enumerate(asm.splitlines()):
        line = raw_line.strip()
        match = re.fullmatch(
            r"(max\.f32|min\.f32|setp\.nan\.f32|selp\.f32)\s+([^;]+);", line
        )
        if not match:
            continue
        opcode, operands_text = match.groups()
        parsed[opcode].append(
            (index, [operand.strip() for operand in operands_text.split(",")])
        )

    for opcode in _PTX_OPCODES:
        if len(parsed[opcode]) != 1:
            raise AssertionError(
                f"{function_name} ({source_name}): expected exactly one {opcode} "
                f"instruction, found {len(parsed[opcode])}"
            )

    max_index, max_ops = parsed["max.f32"][0]
    min_index, min_ops = parsed["min.f32"][0]
    setp_index, setp_ops = parsed["setp.nan.f32"][0]
    selp_index, selp_ops = parsed["selp.f32"][0]

    if len(max_ops) != 3 or len(min_ops) != 3 or len(setp_ops) != 3 or len(selp_ops) != 4:
        raise AssertionError(
            f"{function_name} ({source_name}): malformed PTX operands: "
            f"max={max_ops} min={min_ops} setp={setp_ops} selp={selp_ops}"
        )

    max_dst, max_a, max_b = max_ops
    min_dst, min_a, min_b = min_ops
    setp_dst, setp_a, setp_b = setp_ops
    selp_dst, selp_true, selp_false, selp_pred = selp_ops

    if not (max_index < min_index < selp_index):
        raise AssertionError(
            f"{function_name} ({source_name}): finite max/min clamp must precede selp.f32"
        )
    if not setp_index < selp_index:
        raise AssertionError(
            f"{function_name} ({source_name}): setp.nan.f32 predicate must be "
            "defined before selp.f32"
        )
    if max_dst != min_dst:
        raise AssertionError(
            f"{function_name} ({source_name}): clamp destination mismatch "
            f"max->{max_dst} min->{min_dst}"
        )
    if (max_a, max_b) != ("$1", "$2"):
        raise AssertionError(
            f"{function_name} ({source_name}): max.f32 must clamp original input "
            f"$1 against -BF16_MAX $2, got {max_ops}"
        )
    if (min_a, min_b) != (max_dst, "$3"):
        raise AssertionError(
            f"{function_name} ({source_name}): min.f32 must clamp {max_dst} "
            f"against +BF16_MAX $3, got {min_ops}"
        )
    if (setp_a, setp_b) != ("$1", "$1"):
        raise AssertionError(
            f"{function_name} ({source_name}): setp.nan.f32 must test original "
            f"input $1, got {setp_ops}"
        )
    if selp_dst != "$0":
        raise AssertionError(
            f"{function_name} ({source_name}): selp.f32 destination must be $0, "
            f"got {selp_dst}"
        )
    if selp_pred != setp_dst:
        raise AssertionError(
            f"{function_name} ({source_name}): selp predicate {selp_pred} does "
            f"not match setp.nan destination {setp_dst}"
        )
    if selp_true != "$1" or selp_false != max_dst:
        raise AssertionError(
            f"{function_name} ({source_name}): selp.f32 must select original $1 "
            f"when predicate is true (NaN) and clamped {max_dst} otherwise, "
            f"got {selp_ops}"
        )
