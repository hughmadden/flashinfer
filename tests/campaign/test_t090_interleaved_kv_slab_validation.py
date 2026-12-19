"""T090 / DSF-B090: Interleaved KV-slab/storage_offset cache layouts unvalidated.

Raw lead S10-03 (PR #491).  ``compressed_api._validate_compressed_cache_layout``
checks only page width and 16-byte page stride alignment for deepseek_v41 and
never rejects overlapping page strides; the FP8 DSA indexer
``_split_index_k_cache_runtime_views`` validates only stride(-1)==1 and accepts
overlapping or misaligned page strides.  Valid interleaved multi-plane DSV4.1
slab views (stride(0) > row bytes, storage_offset=18432, 16B aligned) must be
accepted while overlapping/misaligned/mismatched-stride views must raise rather
than silently read/write wrong offsets.  GPU 0-ULP parity with contiguous pools
is not runnable on the CPU baseline.
"""

from __future__ import annotations

import torch


def _expect_value_error(failures: list[str], label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        return
    except Exception as exc:
        failures.append(f"{label} raised {type(exc).__name__}, expected ValueError: {exc}")
    else:
        failures.append(f"{label} was accepted, expected ValueError")


def test_t090_interleaved_kv_slab_layout_contract():
    from b12x.attention._shared.mla.compressed_api import (
        _validate_compressed_cache_layout,
    )
    from b12x.attention.dsa_indexer import kernel as dsa_kernel

    failures: list[str] = []
    page_size = 64
    swa_width = page_size * 528  # deepseek_v41 SWA page payload
    idx_width = page_size * 288  # deepseek_v41 indexed page payload

    # 1. Compressed MLA cache layout validation rejects overlapping page strides.
    storage = torch.empty((4, swa_width), dtype=torch.uint8)
    overlapping = torch.as_strided(
        storage,
        size=(2, swa_width),
        stride=(swa_width - 16, 1),
    )
    _expect_value_error(
        failures,
        "compressed _validate_compressed_cache_layout(overlapping swa page stride)",
        lambda: _validate_compressed_cache_layout(
            overlapping,
            page_size=page_size,
            name="swa_k_cache",
            cache_format="deepseek_v41",
            cache_kind="swa",
        ),
    )

    # 2. Valid 8-plane interleaved DSV4.1 indexed slab with storage_offset=18432.
    planes = 8
    pages = 2
    plane_bytes = pages * idx_width
    binding = torch.zeros(planes * plane_bytes + 2 * idx_width, dtype=torch.uint8)
    interleaved = torch.as_strided(
        binding,
        size=(pages, idx_width),
        stride=(planes * idx_width, 1),
        storage_offset=18432,
    )
    if interleaved.storage_offset() != 18432:
        failures.append(
            f"test fixture storage_offset={interleaved.storage_offset()}, expected 18432"
        )
    if interleaved.stride(0) <= interleaved.shape[1]:
        failures.append("test fixture stride(0) is not larger than the row payload")
    try:
        _validate_compressed_cache_layout(
            interleaved,
            page_size=page_size,
            name="indexed_k_cache",
            cache_format="deepseek_v41",
            cache_kind="indexed",
        )
    except Exception as exc:
        failures.append(
            "valid interleaved 8-plane DSV4.1 slab was rejected: "
            f"{type(exc).__name__}: {exc}"
        )

    # Empty non-contiguous view must preserve its storage offset through validation.
    empty = torch.as_strided(
        binding,
        size=(0, idx_width),
        stride=(planes * idx_width, 1),
        storage_offset=18432,
    )
    try:
        _validate_compressed_cache_layout(
            empty,
            page_size=page_size,
            name="indexed_k_cache",
            cache_format="deepseek_v41",
            cache_kind="indexed",
            allow_empty=True,
        )
    except Exception as exc:
        failures.append(
            f"empty interleaved slab rejected: {type(exc).__name__}: {exc}"
        )
    if empty.storage_offset() != 18432:
        failures.append(
            f"empty interleaved slab storage_offset became {empty.storage_offset()}, "
            "expected 18432"
        )

    # 3. FP8 DSA indexer runtime view split must reject overlapping page strides.
    dsa_width = dsa_kernel._PAGE_SIZE * (
        dsa_kernel._INDEX_HEAD_DIM + dsa_kernel._SCALE_BYTES
    )
    dsa_storage = torch.zeros((4, dsa_width), dtype=torch.uint8)
    dsa_overlap = torch.as_strided(
        dsa_storage,
        size=(2, dsa_width),
        stride=(dsa_width - 16, 1),
    )
    _expect_value_error(
        failures,
        "DSA _split_index_k_cache_runtime_views(overlapping page stride)",
        lambda: dsa_kernel._split_index_k_cache_runtime_views(dsa_overlap),
    )

    # 4. FP8 DSA runtime views must reject misaligned page strides (8-byte shifted).
    dsa_misaligned = torch.as_strided(
        dsa_storage,
        size=(2, dsa_width),
        stride=(2 * dsa_width + 8, 1),
    )
    _expect_value_error(
        failures,
        "DSA _split_index_k_cache_runtime_views(misaligned page stride)",
        lambda: dsa_kernel._split_index_k_cache_runtime_views(dsa_misaligned),
    )

    # 5. Valid interleaved DSA FP8 cache slab with aligned offset must split cleanly.
    dsa_planes = 8
    dsa_binding = torch.zeros(
        dsa_planes * 2 * dsa_width + 8192, dtype=torch.uint8
    )
    dsa_valid = torch.as_strided(
        dsa_binding,
        size=(2, dsa_width),
        stride=(dsa_planes * dsa_width, 1),
        storage_offset=2048,
    )
    try:
        k_quant, k_scales = dsa_kernel._split_index_k_cache_runtime_views(dsa_valid)
    except Exception as exc:
        failures.append(
            "valid interleaved DSA index cache was rejected: "
            f"{type(exc).__name__}: {exc}"
        )
    else:
        if tuple(k_quant.shape) != (2, 64, 128) or tuple(k_scales.shape) != (2, 64):
            failures.append(
                "DSA split views returned unexpected shapes: "
                f"{tuple(k_quant.shape)}, {tuple(k_scales.shape)}"
            )

    assert not failures, "\n".join(failures)
