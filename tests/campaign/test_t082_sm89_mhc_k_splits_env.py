"""T082 / DSF-B082: Sm89ReadOnlyFnPartial k-tile assumption and W11B env fail-open.

Raw leads S13-07 and S13-08.  ``_sm89_partial_count`` always returns
``hidden // 64`` for adaptive (default W11B) mode, and ``Sm89ReadOnlyFnPartial``
computes ``k_tiles_per_cta = total_k_tiles // k_splits`` without validating that
the division covers all K tiles (``total_k_tiles % k_splits == 0`` and exactly
two tiles per CTA for the hardcoded 2-tile loop).  Separately,
``B12X_MHC_SPLIT_W11B`` fails open on typos, silently selecting the W11B
layout/kernels instead of raising ``ValueError``.
"""

from __future__ import annotations

import inspect


def test_t082_sm89_mhc_partial_k_splits_and_w11b_env(monkeypatch):
    from b12x.norm.mhc import _split_lagged as sl

    failures: list[str] = []

    # S13-08: strict boolean parsing for B12X_MHC_SPLIT_W11B.
    for bad in ("disable", "fasle", "offf", "2", "auto"):
        monkeypatch.setenv("B12X_MHC_SPLIT_W11B", bad)
        try:
            got = sl.sm89_mhc_split_w11b_enabled()
        except ValueError:
            pass
        except Exception as exc:  # pragma: no cover - diagnostic path
            failures.append(
                f"B12X_MHC_SPLIT_W11B={bad!r} raised {type(exc).__name__}: {exc}"
            )
        else:
            failures.append(
                f"B12X_MHC_SPLIT_W11B={bad!r} returned {got!r}, expected ValueError "
                "(fail-open typo silently selects W11B kernels/layout)"
            )

    valid = {
        "": True,
        "1": True,
        "true": True,
        "on": True,
        "yes": True,
        "0": False,
        "false": False,
        "no": False,
        "off": False,
    }
    for raw, expected in valid.items():
        monkeypatch.setenv("B12X_MHC_SPLIT_W11B", raw)
        try:
            got = sl.sm89_mhc_split_w11b_enabled()
        except Exception as exc:
            failures.append(
                f"B12X_MHC_SPLIT_W11B={raw!r} raised {type(exc).__name__}: {exc}"
            )
        else:
            if got is not expected:
                failures.append(
                    f"B12X_MHC_SPLIT_W11B={raw!r} returned {got!r}, expected {expected!r}"
                )

    # The parsed W11B flag must distinguish the program-cache context.
    monkeypatch.setattr(sl, "_is_sm89_device", lambda _ordinal: True)
    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", "1")
    key_on = sl._readonly_fn_cache_context_key(0, 5120, 1e-20, 1e-6, 20)
    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", "0")
    key_off = sl._readonly_fn_cache_context_key(0, 5120, 1e-20, 1e-6, 20)
    if key_on == key_off:
        failures.append(
            f"_readonly_fn_cache_context_key ignores W11B flag: {key_on!r} == {key_off!r}"
        )

    # S13-07: supported hiddens cover exactly two 128-wide k-tiles per CTA.
    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", "1")
    for hidden in sl.SPLIT_LAGGED_HIDDEN_SIZES:
        splits = sl._sm89_partial_count(1, hidden, adaptive=True)
        kernel = sl.Sm89ReadOnlyFnPartial(hidden)
        if splits * 2 != kernel.total_k_tiles:
            failures.append(
                f"hidden={hidden}: k_splits={splits} * 2 != "
                f"total_k_tiles={kernel.total_k_tiles}"
            )
    kernel_src = inspect.getsource(sl.Sm89ReadOnlyFnPartial.kernel)
    if "lane_k_limit = Int32(32)" not in kernel_src:
        failures.append(
            "Sm89ReadOnlyFnPartial.kernel no longer initialises lane_k_limit = Int32(32)"
        )

    # An unsupported width where total_k_tiles is not exactly 2*k_splits must be
    # rejected (or handled by a generic remainder loop) rather than silently
    # dropping the trailing k-tile.
    bad_hidden = 4128  # total_k_tiles=129, adaptive k_splits=64 -> floor(129/64)=2
    splits = sl._sm89_partial_count(1, bad_hidden, adaptive=True)
    try:
        kernel = sl.Sm89ReadOnlyFnPartial(bad_hidden)
    except ValueError:
        pass
    else:
        total = kernel.total_k_tiles
        if total % splits != 0 or total // splits != 2:
            failures.append(
                f"Sm89ReadOnlyFnPartial({bad_hidden}) accepted geometry with "
                f"total_k_tiles={total}, k_splits={splits}: hardcoded "
                "k_tiles_per_cta=2 leaves trailing tile(s) unread/written wrong"
            )

    assert not failures, "\n".join(failures)
