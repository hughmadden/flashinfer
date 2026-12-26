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
    from b12x.attention._shared.mla import compressed_api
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
    binding = (
        (torch.arange(planes * plane_bytes + 2 * idx_width) % 251).to(torch.uint8)
    )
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
        byte_view = compressed_api._compressed_sparse_mla_cache_byte_view(
            interleaved, name="indexed_k_cache"
        )
        if byte_view.data_ptr() != binding.data_ptr() + 18432:
            failures.append(
                f"compressed byte view base offset={byte_view.data_ptr() - binding.data_ptr()}, "
                "expected 18432"
            )
        if tuple(byte_view.stride()) != (planes * idx_width, 1):
            failures.append(
                f"compressed byte view stride changed to {tuple(byte_view.stride())}"
            )
        if byte_view.storage_offset() != 18432:
            failures.append(
                f"compressed byte view storage_offset={byte_view.storage_offset()}, expected 18432"
            )
        for page in range(pages):
            page_start = 18432 + page * planes * idx_width
            if not torch.equal(byte_view[page], binding[page_start:page_start + idx_width]):
                failures.append(
                    f"compressed byte view page {page} values diverge from slab offset {page_start}"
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

    # 5. Valid interleaved DSA FP8 cache slab with aligned offset must split cleanly
    #    and preserve the exact per-page byte offsets and values.
    dsa_planes = 8
    dsa_binding = (
        (torch.arange(dsa_planes * 2 * dsa_width + 8192) % 241).to(torch.uint8)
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
        page_size_dsa = dsa_kernel._PAGE_SIZE
        head_dim = dsa_kernel._INDEX_HEAD_DIM
        scale_bytes = dsa_kernel._SCALE_BYTES
        data_bytes = page_size_dsa * head_dim
        expected_stride = dsa_planes * dsa_width
        if tuple(k_quant.shape) != (2, page_size_dsa, head_dim) or tuple(k_scales.shape) != (
            2,
            page_size_dsa,
        ):
            failures.append(
                "DSA split views returned unexpected shapes: "
                f"{tuple(k_quant.shape)}, {tuple(k_scales.shape)}"
            )
        if k_quant.data_ptr() != dsa_binding.data_ptr() + 2048:
            failures.append(
                f"DSA k_quant base offset={k_quant.data_ptr() - dsa_binding.data_ptr()}, "
                "expected 2048"
            )
        if k_scales.data_ptr() != dsa_binding.data_ptr() + 2048 + data_bytes:
            failures.append(
                f"DSA k_scales base offset={k_scales.data_ptr() - dsa_binding.data_ptr()}, "
                f"expected {2048 + data_bytes}"
            )
        if int(k_quant.stride(0)) != expected_stride:
            failures.append(
                f"DSA k_quant page stride={k_quant.stride(0)}, expected {expected_stride}"
            )
        for page in range(2):
            page_start = 2048 + page * expected_stride
            expected_quant = dsa_binding[
                page_start:page_start + data_bytes
            ].reshape(page_size_dsa, head_dim)
            if not torch.equal(k_quant[page], expected_quant):
                failures.append(
                    f"DSA k_quant page {page} does not match slab offset {page_start}"
                )
            expected_scale_bytes = dsa_binding[
                page_start + data_bytes:page_start + data_bytes + page_size_dsa * scale_bytes
            ]
            if not torch.equal(
                k_scales[page].contiguous().view(torch.uint8),
                expected_scale_bytes,
            ):
                failures.append(
                    f"DSA k_scales page {page} does not match slab offset "
                    f"{page_start + data_bytes}"
                )

    assert not failures, "\n".join(failures)


def test_t090_dsv41_prefill_mg_direct_stride_handling(monkeypatch):
    """DSV4.1 run_unified_prefill_mg uses cache stride(0)*item_size directly for main/extra."""
    from types import SimpleNamespace

    from b12x.attention._shared.mla import prefill_mg
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )
    rows, heads, page_size = 2, 16, 64
    swa_row = page_size * 528
    extra_row = page_size * 288
    swa_stride = swa_row * 3
    extra_stride = extra_row * 5
    swa_backing = (torch.arange(4 * swa_stride) % 251).to(torch.uint8)
    extra_backing = (torch.arange(4 * extra_stride) % 239).to(torch.uint8)
    swa_cache = torch.as_strided(
        swa_backing,
        size=(3, swa_row),
        stride=(swa_stride, 1),
        storage_offset=1024,
    )
    extra_cache = torch.as_strided(
        extra_backing,
        size=(2, extra_row),
        stride=(extra_stride, 1),
        storage_offset=512,
    )
    q = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    topk = torch.zeros((rows, 128), dtype=torch.int32)
    extra_topk = torch.zeros((rows, 64), dtype=torch.int32)
    lengths = torch.full((rows,), 128, dtype=torch.int32)
    output = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    lse = torch.empty((rows, heads), dtype=torch.float32)

    captured: list[tuple] = []

    def fake_flat(*args, **kwargs):
        captured.append(args)
        return SimpleNamespace(args=args, kwargs=kwargs)

    monkeypatch.setattr(
        prefill_mg, "_sparse_mla_prefill_mg_flat_launch", fake_flat
    )
    # prepared=object() forces the flat-launch path so the CPU test captures the
    # exact stride arguments without tracing the CuTe kernel.
    prefill_mg.run_unified_prefill_mg(
        q=q,
        kv_cache=swa_cache,
        topk_indices=topk,
        sm_scale=0.1,
        page_block_size=page_size,
        topk_length=lengths,
        output=output,
        lse_out=lse,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        extra_kv_cache=extra_cache,
        extra_indices=extra_topk,
        extra_page_block_size=page_size,
        traits_override=traits,
        prepared=object(),
    )
    assert len(captured) == 1
    args = captured[0]
    if int(args[15]) != swa_stride or int(args[26]) != extra_stride:
        raise AssertionError(
            "DSV4.1 direct prefill strides wrong: "
            f"main={args[15]} expected {swa_stride}, extra={args[26]} expected {extra_stride}"
        )
    # The flat kernel buffer must start at the view's storage_offset and span the
    # physical interleaved page stride.
    main_flat, extra_flat = args[1], args[7]
    if main_flat.data_ptr() != swa_cache.data_ptr():
        raise AssertionError(
            "DSV4.1 main flat cache base does not preserve storage_offset"
        )
    if extra_flat.data_ptr() != extra_cache.data_ptr():
        raise AssertionError(
            "DSV4.1 extra flat cache base does not preserve storage_offset"
        )
    if int(main_flat.numel()) < 2 * swa_stride or int(extra_flat.numel()) < extra_stride:
        raise AssertionError(
            "DSV4.1 flat cache span does not cover interleaved page stride: "
            f"main={main_flat.numel()} extra={extra_flat.numel()}"
        )
    if not torch.equal(
        main_flat[:swa_stride], swa_backing[1024:1024 + swa_stride]
    ):
        raise AssertionError("DSV4.1 main flat cache values diverge from slab offset")
    if not torch.equal(
        extra_flat[:extra_stride], extra_backing[512:512 + extra_stride]
    ):
        raise AssertionError("DSV4.1 extra flat cache values diverge from slab offset")

    # Explicit stride overrides remain authoritative for both caches.
    captured.clear()
    prefill_mg.run_unified_prefill_mg(
        q=q,
        kv_cache=swa_cache,
        topk_indices=topk,
        sm_scale=0.1,
        page_block_size=page_size,
        topk_length=lengths,
        output=output,
        lse_out=lse,
        stride_kv_block=1234,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        extra_kv_cache=extra_cache,
        extra_indices=extra_topk,
        extra_page_block_size=page_size,
        stride_extra_kv_block=5678,
        traits_override=traits,
        prepared=object(),
    )
    assert len(captured) == 1
    assert int(captured[0][15]) == 1234
    assert int(captured[0][26]) == 5678
