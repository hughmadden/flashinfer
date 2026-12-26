"""Source-contract parser for DSF-B071 NaN-propagating BF16 saturation.

The review mutant ``selp.f32 $0, clamped, clamped, is_nan;`` keeps the
instruction mnemonics present while silently discarding NaN.  Parse the real
``llvm.inline_asm(...)`` AST call in ``_saturate_bf16_f32`` and verify:

* the call's operand list is ordered ``[v, -_BF16_MAX, _BF16_MAX]`` and its
  constraint string is ``"=f,f,f,f"`` (no swapped-sign bypass);
* each operand's ``ir_value`` keywords bind ``loc=loc`` and ``ip=ip`` by value,
  not just by keyword name;
* the helper's executable body is a single direct ``return`` of the validated
  ``Float32(llvm.inline_asm(...))`` wrapper, with no prior statements or
  reassignments that could discard or alter the original input;
* the PTX instruction operands make the predicate test the original input
  ``$1`` and make ``selp`` select ``$1`` (not ``clamped``) when that predicate
  is true;
* every non-empty PTX line is one of the explicit allowlisted constructs
  (``{``, ``}``, ``.reg ...;`` or exactly one of the four instructions), so
  injected instructions cannot slip past the parser;
* no other string literal in the function (for example a docstring) carries
  the inline PTX markers instead of the call itself.
"""

from __future__ import annotations

import ast
import re

_PTX_OPCODES = ("max.f32", "min.f32", "setp.nan.f32", "selp.f32")
_PTX_MARKERS = ("selp.f32", ".reg .f32 clamped")
_EXPECTED_OPERANDS = ("v", "-_BF16_MAX", "_BF16_MAX")
_EXPECTED_CONSTRAINTS = "=f,f,f,f"
_REG_LINE_RE = re.compile(
    r"\.reg\s+\.(f32|pred)\s+([A-Za-z_][A-Za-z0-9_]*);"
)
_INSTRUCTION_RE = re.compile(
    r"(max\.f32|min\.f32|setp\.nan\.f32|selp\.f32)\s+([^;]+);"
)


def _is_llvm_inline_asm_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "inline_asm"
        and isinstance(func.value, ast.Name)
        and func.value.id == "llvm"
    )


def _operand_expression(
    node: ast.AST, function_name: str, source_name: str, index: int
) -> str:
    """Validate ``Float32(<expr>).ir_value(loc=loc, ip=ip)`` and return ``<expr>``."""
    if not (
        isinstance(node, ast.Call)
        and not node.args
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "ir_value"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "Float32"
        and len(node.func.value.args) == 1
        and not node.func.value.keywords
    ):
        raise AssertionError(
            f"{function_name} ({source_name}): inline_asm operand {index} must be "
            f"Float32(<expr>).ir_value(...), got {ast.unparse(node)}"
        )
    keyword_values: dict[str, str] = {}
    for kw in node.keywords:
        if kw.arg not in ("loc", "ip"):
            raise AssertionError(
                f"{function_name} ({source_name}): inline_asm operand {index} has "
                f"unexpected keyword {ast.unparse(kw)}"
            )
        if kw.arg in keyword_values:
            raise AssertionError(
                f"{function_name} ({source_name}): inline_asm operand {index} "
                f"duplicates keyword {kw.arg}"
            )
        if not (isinstance(kw.value, ast.Name) and kw.value.id == kw.arg):
            raise AssertionError(
                f"{function_name} ({source_name}): inline_asm operand {index} "
                f"keyword {kw.arg}= must bind {kw.arg}, got {ast.unparse(kw.value)}"
            )
        keyword_values[kw.arg] = kw.value.id
    if set(keyword_values) != {"loc", "ip"}:
        raise AssertionError(
            f"{function_name} ({source_name}): inline_asm operand {index} must "
            f"pass loc=loc, ip=ip, got keywords {sorted(keyword_values)}"
        )
    return ast.unparse(node.func.value.args[0])


def _assert_direct_asm_return(
    function: ast.FunctionDef,
    call: ast.Call,
    function_name: str,
    source_name: str,
) -> None:
    """Require ``function`` to be a docstring plus one direct wrapped return.

    The validated ``llvm.inline_asm`` call must be the return expression itself,
    wrapped directly in ``Float32(...)``.  Any earlier statement (for example a
    reassignment of ``v``) could change or discard the original input before the
    validated assembly sees it, so reject it explicitly.
    """
    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        raise AssertionError(
            f"{function_name} ({source_name}): body must be a single direct "
            f"return with no prior statements or reassignments, got "
            f"{[type(stmt).__name__ for stmt in function.body]}"
        )
    return_value = body[0].value
    if not (
        isinstance(return_value, ast.Call)
        and not return_value.keywords
        and len(return_value.args) == 1
        and isinstance(return_value.func, ast.Name)
        and return_value.func.id == "Float32"
        and return_value.args[0] is call
    ):
        raise AssertionError(
            f"{function_name} ({source_name}): return must directly wrap the "
            f"validated llvm.inline_asm(...) call in Float32(...), got "
            f"{ast.unparse(body[0])}"
        )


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

    inline_asm_calls = [
        node for node in ast.walk(function) if _is_llvm_inline_asm_call(node)
    ]
    if len(inline_asm_calls) != 1:
        raise AssertionError(
            f"expected exactly one llvm.inline_asm(...) call in {function_name} "
            f"({source_name}), found {len(inline_asm_calls)}"
        )
    call = inline_asm_calls[0]
    _assert_direct_asm_return(function, call, function_name, source_name)
    if len(call.args) != 4:
        raise AssertionError(
            f"{function_name} ({source_name}): llvm.inline_asm must pass 4 "
            f"positional arguments (type, operands, asm, constraints), got "
            f"{len(call.args)}"
        )
    type_arg, operands_arg, asm_arg, constraints_arg = call.args

    if not (
        isinstance(type_arg, ast.Call)
        and isinstance(type_arg.func, ast.Attribute)
        and type_arg.func.attr == "f32"
        and isinstance(type_arg.func.value, ast.Name)
        and type_arg.func.value.id == "T"
        and not type_arg.args
        and not type_arg.keywords
    ):
        raise AssertionError(
            f"{function_name} ({source_name}): llvm.inline_asm result type must "
            f"be T.f32(), got {ast.unparse(type_arg)}"
        )

    if not isinstance(operands_arg, ast.List) or len(operands_arg.elts) != 3:
        raise AssertionError(
            f"{function_name} ({source_name}): llvm.inline_asm must bind exactly "
            f"3 operands, got {ast.unparse(operands_arg)}"
        )
    operand_exprs = tuple(
        _operand_expression(elt, function_name, source_name, index)
        for index, elt in enumerate(operands_arg.elts)
    )
    if operand_exprs != _EXPECTED_OPERANDS:
        raise AssertionError(
            f"{function_name} ({source_name}): inline_asm operands must be "
            f"[v, -_BF16_MAX, _BF16_MAX], got {list(operand_exprs)}"
        )

    if not (isinstance(asm_arg, ast.Constant) and isinstance(asm_arg.value, str)):
        raise AssertionError(
            f"{function_name} ({source_name}): inline_asm PTX must be a literal "
            f"string constant, got {ast.unparse(asm_arg)}"
        )
    if not (
        isinstance(constraints_arg, ast.Constant)
        and isinstance(constraints_arg.value, str)
    ):
        raise AssertionError(
            f"{function_name} ({source_name}): inline_asm constraints must be a "
            f"literal string constant, got {ast.unparse(constraints_arg)}"
        )
    if constraints_arg.value != _EXPECTED_CONSTRAINTS:
        raise AssertionError(
            f"{function_name} ({source_name}): inline_asm constraints must be "
            f'"{_EXPECTED_CONSTRAINTS}", got "{constraints_arg.value}"'
        )

    asm = asm_arg.value
    for node in ast.walk(function):
        if node is asm_arg:
            continue
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and any(marker in node.value for marker in _PTX_MARKERS)
        ):
            raise AssertionError(
                f"{function_name} ({source_name}): unexpected inline PTX text "
                f"outside the llvm.inline_asm call: {node.value!r}"
            )
    return asm


def assert_saturate_bf16_nan_contract(
    source_text: str,
    *,
    function_name: str = "_saturate_bf16_f32",
    source_name: str = "<source>",
) -> None:
    """Verify inline_asm operands, constraints, PTX allowlist and NaN selection."""
    asm = _extract_saturate_ptx(source_text, function_name, source_name)
    parsed: dict[str, list[tuple[int, list[str]]]] = {op: [] for op in _PTX_OPCODES}
    declared_regs: dict[str, str] = {}

    for index, raw_line in enumerate(asm.splitlines()):
        line = raw_line.strip()
        if not line or line in ("{", "}"):
            continue
        reg_match = _REG_LINE_RE.fullmatch(line)
        if reg_match:
            reg_type, reg_name = reg_match.groups()
            if reg_name in declared_regs:
                raise AssertionError(
                    f"{function_name} ({source_name}): duplicate PTX register "
                    f"declaration {reg_name!r} at line {index + 1}"
                )
            declared_regs[reg_name] = reg_type
            continue
        match = _INSTRUCTION_RE.fullmatch(line)
        if not match:
            raise AssertionError(
                f"{function_name} ({source_name}): unrecognized PTX line "
                f"{index + 1}: {line!r}"
            )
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

    def _is_operand(token: str, allowed_regs: tuple[str, ...], want_type: str) -> bool:
        if token in allowed_regs:
            return declared_regs.get(token) == want_type
        if re.fullmatch(r"\$[0-3]", token):
            return True
        return False

    expected_f32 = (max_dst, max_a, max_b, min_a, min_b, selp_dst, selp_true, selp_false)
    if not all(_is_operand(token, (max_dst,), "f32") for token in expected_f32):
        raise AssertionError(
            f"{function_name} ({source_name}): f32 instruction operand is not a "
            f"declared .f32 register or $0..$3: {expected_f32}"
        )
    if declared_regs.get(setp_dst) != "pred" or not all(
        _is_operand(token, (max_dst,), "f32") for token in (setp_a, setp_b)
    ):
        raise AssertionError(
            f"{function_name} ({source_name}): predicate/register declarations "
            f"do not match instruction operands: {declared_regs}"
        )
    if declared_regs.get(selp_pred) != "pred":
        raise AssertionError(
            f"{function_name} ({source_name}): selp predicate {selp_pred} is not "
            f"a declared .pred register: {declared_regs}"
        )
