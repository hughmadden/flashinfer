# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T057 / DSF-B057: Engram token map must skip unreachable tokenizer IDs."""

from __future__ import annotations

from b12x.sequence import engram


class _NativeBackend:
    def __init__(self, count: int):
        self._count = count
        self._texts = [f"token{i}" for i in range(count)]

    def decode(self, ids, skip_special_tokens=False):
        token_id = ids[0]
        return self._texts[token_id] if 0 <= token_id < self._count else ""

    def id_to_token(self, token_id):
        return self._texts[token_id] if 0 <= token_id < self._count else None


class _OverreportingBackend(_NativeBackend):
    def __init__(self, reachable: int, capacity: int):
        super().__init__(reachable)
        self._capacity = capacity

    def id_to_token(self, token_id):
        # Unreachable trailing IDs (fastokens capacity over-count) return None.
        return super().id_to_token(token_id)


class _FakeTokenizer:
    def __init__(self, backend, capacity: int):
        self.backend_tokenizer = backend
        self._capacity = capacity

    def __len__(self):
        return self._capacity


def test_t057_compressed_token_map_skips_unreachable_ids():
    reachable, capacity = 100, 103
    tokenizer = _FakeTokenizer(_OverreportingBackend(reachable, capacity), capacity)
    lookup, size = engram.build_compressed_token_map(tokenizer)
    assert size == reachable, (
        f"unreachable tokenizer IDs with id_to_token() is None created a phantom empty-key token: "
        f"size={size}, expected {reachable} (lookup length {len(lookup)})"
    )
    assert len({lookup[token_id] for token_id in range(reachable)}) == reachable
    assert all(0 <= lookup[token_id] < size for token_id in range(reachable))


def test_t057_native_tokenizer_size_unchanged():
    count = 100
    tokenizer = _FakeTokenizer(_NativeBackend(count), count)
    lookup, size = engram.build_compressed_token_map(tokenizer)
    assert size == count
    assert len(lookup) == count
    assert len(set(lookup)) == count
