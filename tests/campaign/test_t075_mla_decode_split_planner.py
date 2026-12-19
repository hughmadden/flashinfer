"""T075 / DSF-B075: compressed-MLA decode split count varies with batch rows.

Raw lead S17-07.  Pure CPU planner test on ``plan_unified_decode_splits``.
"""

from __future__ import annotations


def test_t075_compressed_mla_decode_split_count_row_independent():
    from b12x.attention._shared.mla.kernel import plan_unified_decode_splits

    failures: list[str] = []
    for sm_count in (114, 128):
        results = []
        for rows in range(1, 9):
            num_chunks, num_splits, chunks_per_split = plan_unified_decode_splits(
                topk=128,
                extra_topk=512,
                max_chunks=256,
                num_tokens=rows,
                h_blocks=8,
                sm_count=sm_count,
            )
            results.append((rows, num_chunks, num_splits, chunks_per_split))
        splits = [r[2] for r in results]
        if len(set(splits)) != 1:
            failures.append(
                f"sm_count={sm_count}: num_splits changes with num_tokens for "
                f"topk=128 extra_topk=512 h_blocks=8: {results}"
            )
        # Sanity: explicit split pinning is respected and row-independent.
        pinned = [
            plan_unified_decode_splits(
                topk=128,
                extra_topk=512,
                max_chunks=256,
                num_tokens=rows,
                h_blocks=8,
                sm_count=sm_count,
                forced_num_splits=3,
            )[1]
            for rows in range(1, 9)
        ]
        assert pinned == [3] * 8

    assert not failures, "\n".join(failures)
