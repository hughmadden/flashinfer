"""T084 review remediation: sanitized validity in every DSV4.1 mask path.

K1 Astra found that with W13D disabled the SM89 prefill mask reread the raw
top-k indices and only rejected negatives, letting positive OOB KV indices
survive into softmax even though the payload load was skipped.
"""

from __future__ import annotations

import ast
from pathlib import Path


def _module_tree():
    from b12x.attention._shared.mla import _prefill_mg_sm89

    path = Path(_prefill_mg_sm89.__file__)
    return path, ast.parse(path.read_text(encoding="utf-8"))


def _functions(tree):
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_t084_dsv41_masks_use_sanitized_tag_for_both_w13d_settings():
    path, tree = _module_tree()
    funcs = _functions(tree)
    source = path.read_text(encoding="utf-8")

    # The defective raw-global-index helper must be gone.
    assert "s3_mask_and_scale_global_mg2" not in source

    def call_name(node):
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return None

    for fn_name in ("_run_dsv41_bf16_tile", "_body"):
        fn = funcs[fn_name]
        tag_calls = [
            node
            for node in ast.walk(fn)
            if call_name(node) == "s3_mask_and_scale_smem_tag_mg2"
        ]
        assert len(tag_calls) == 1, (fn_name, [c.lineno for c in tag_calls])
        # The tag-based mask call must not be gated on the W13D compile-time
        # switch: both settings consume the same sanitized producer tag.
        parents = {}
        for parent in ast.walk(fn):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        cur = tag_calls[0]
        while cur in parents:
            cur = parents[cur]
            if isinstance(cur, ast.If):
                assert "sm89_w13d" not in ast.unparse(cur.test), (
                    f"{fn_name}:{tag_calls[0].lineno} tag mask still gated by W13D"
                )

        # Every pre-hopper mask dispatch in this function uses the tag path;
        # raw global-index mask calls may only remain in the post-hopper else.
        for node in ast.walk(fn):
            if not isinstance(node, ast.If):
                continue
            test = ast.unparse(node.test)
            body_names = {
                call_name(sub)
                for stmt in node.body
                for sub in ast.walk(stmt)
                if call_name(sub) is not None
            }
            orelse_names = {
                call_name(sub)
                for stmt in node.orelse
                for sub in ast.walk(stmt)
                if call_name(sub) is not None
            }
            mask_names = {
                "s3_mask_and_scale_smem_tag_mg2",
                "s3_mask_and_scale_global",
                "s3_mask_and_scale_global_mg2",
            }
            if not ((body_names | orelse_names) & mask_names):
                continue
            if "target_is_pre_hopper" in test:
                assert "s3_mask_and_scale_smem_tag_mg2" in body_names
                assert "s3_mask_and_scale_global" not in body_names
            if "sm89_dsv41_fp8_qk" in test:
                assert "s3_mask_and_scale_smem_tag_mg2" in body_names
                assert "s3_mask_and_scale_global" not in body_names

    # The tag-based mask must mask tag==2 (the producer's invalid marker).
    tag_fn = funcs["s3_mask_and_scale_smem_tag_mg2"]
    tag_src = ast.unparse(tag_fn)
    assert "Uint32(2)" in tag_src
    assert "mask0" in tag_src and "mask1" in tag_src

    # Producer: every valid-tag (Uint32(1/0)) write must be guarded by the
    # stale-slot capacity upper bound, in both W13D and non-W13D branches.
    gather = funcs["_gather_dsv41_mg"]
    invalid_defaults = 0
    for node in ast.walk(gather):
        if isinstance(node, ast.Assign):
            targets = [ast.unparse(t) for t in node.targets]
            value = ast.unparse(node.value)
            if "source_tag" in targets and "Uint32(2)" in value:
                invalid_defaults += 1
    assert invalid_defaults >= 4, (
        f"expected default invalid tag writes in all gather branches, got {invalid_defaults}"
    )

    parents = {}
    for parent in ast.walk(gather):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    valid_sites = 0
    for node in ast.walk(gather):
        if not isinstance(node, ast.Assign):
            continue
        targets = [ast.unparse(t) for t in node.targets]
        value = ast.unparse(node.value)
        if any("source_tag" in t for t in targets) and (
            "Uint32(1 if dsv41_swa else 0)" in value
        ):
            valid_sites += 1
            cur = node
            seen_strict_upper = False
            seen_non_strict = False
            while cur in parents:
                cur = parents[cur]
                if isinstance(cur, (ast.If, ast.While)):
                    for cmp_node in ast.walk(cur.test):
                        if not isinstance(cmp_node, ast.Compare):
                            continue
                        text = ast.unparse(cmp_node)
                        if "slot_capacity" not in text:
                            continue
                        if any(isinstance(op, ast.Lt) for op in cmp_node.ops):
                            seen_strict_upper = True
                        if any(isinstance(op, ast.LtE) for op in cmp_node.ops):
                            seen_non_strict = True
            assert seen_strict_upper and not seen_non_strict, (
                f"valid source_tag assignment at line {node.lineno} requires a "
                "strict `< slot_capacity` upper-bound guard (`<=` would admit "
                "the first invalid slot)"
            )
    assert valid_sites >= 3, (
        f"expected valid-tag assignments for non-W13D, W13D, and FP8 paths, "
        f"got {valid_sites}"
    )

def test_t084_sanitized_tag_masks_positive_oob_for_both_w13d_settings():
    """Semantic producer-tag -> mask model exercising both W13D branches."""

    def producer_tag(idx, entry, g_start, g_end, slot_capacity, w13d_enabled):
        # Mirrors _gather_dsv41_mg: the W13D coalesced 64-thread IO branch
        # pre-clamps my_idx against slot_capacity and initialises out-of-window
        # lanes to -1; the standard branch tests each entry directly.  Both
        # must emit invalid sentinel 2 for negative, OOB, and out-of-window
        # entries, and a valid tag (0/1) otherwise.
        if w13d_enabled:
            tile_valid = max(0, min(g_end - g_start, 64))
            my_idx = -1
            if entry < tile_valid:
                my_idx = idx
                if my_idx >= slot_capacity:
                    my_idx = -1
            return 2 if my_idx < 0 else 1
        if g_start + entry >= g_end:
            return 2
        if idx < 0 or idx >= slot_capacity:
            return 2
        return 1

    slot_capacity = 1024
    g_start, g_end = 0, 8
    candidates = [-1, 0, 1023, 1024, 1025, 2_147_483_647]
    for w13d_enabled in (True, False):
        for idx in candidates:
            tag = producer_tag(idx, 0, g_start, g_end, slot_capacity, w13d_enabled)
            # Both W13D settings route through s3_mask_and_scale_smem_tag_mg2,
            # which masks tag == 2 and keeps tag 0/1.
            masked = tag == 2
            if idx < 0 or idx >= slot_capacity:
                assert masked, (
                    f"W13D={w13d_enabled}: index {idx} was not masked "
                    "(positive OOB can enter softmax)"
                )
            else:
                assert not masked, f"W13D={w13d_enabled}: valid index {idx} masked"
        # Out-of-window entries are masked even when their index is valid; the
        # W13D branch keys this off tile_valid, the standard branch off g_end.
        assert (
            producer_tag(3, 8, g_start, g_end, slot_capacity, w13d_enabled) == 2
        )
        assert (
            producer_tag(3, 7, g_start, g_end, slot_capacity, w13d_enabled) != 2
        )
        # Boundary: slot_capacity-1 valid, slot_capacity invalid in both paths.
        assert (
            producer_tag(1023, 0, g_start, g_end, slot_capacity, w13d_enabled) != 2
        )
        assert (
            producer_tag(1024, 0, g_start, g_end, slot_capacity, w13d_enabled) == 2
        )
