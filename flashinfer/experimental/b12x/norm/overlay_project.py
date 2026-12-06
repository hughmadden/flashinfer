# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""In-place per-row low-rank overlay projection for BF16 activations.

Applies ``y' = c * y - alpha * A (B^T y)`` per token row (and across all streams
for multi-stream residual tensors) indexed by each request's FP32
``overlay_slot`` core parameter:

- ``overlay_slot == 0`` (stock): block exits without reading or writing ``x``,
  preserving bit-identical stock activations in mixed batches.
- ``overlay_slot == v`` (``1 <= v <= max_overlays``): looks up
  ``(a_offset, b_offset, rank, c_offset_plus1) = meta[v - 1, site, layer]`` and
  ``alpha = scales[v - 1, site, layer]`` in FP32 vector pool ``pool``.
  When ``c_offset_plus1 <= 0``, ``c == 1`` (ordinary low-rank projection, e.g.
  drowzeys/keys and GLP). When ``c_offset_plus1 >= 1``,
  ``c = pool[c_offset_plus1 - 1]`` (exact grimjim norm-preserving biprojection,
  e.g. WARMIND-1017). All-zero ``meta`` is therefore a guaranteed identity no-op.
- Works identically on SM89 and SM120/SM121 (pure CuTe-DSL warp + smem FP32
  reductions, no architecture-specific instructions).
"""

from __future__ import annotations

import torch

from ._overlay_project_preparation import (
    OverlayProjectQuery,
    OverlayProjectState,
    TUNING,
    plan,
)

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64

    from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
    from b12x._lib.program_cache import program_cache
    from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    _HAS_CUTE = True
except ImportError:
    _HAS_CUTE = False


if _HAS_CUTE:

    class OverlayRowProject:
        def __init__(self, hidden_size: int, streams: int, max_rank: int, single_request: bool):
            self.hidden_size = hidden_size
            self.streams = streams
            self.max_rank = max_rank
            self.single_request = single_request

        @cute.jit
        def __call__(
            self,
            x: cute.Pointer,
            requests: cute.Pointer,
            overlay_slots: cute.Pointer,
            meta: cute.Pointer,
            scales: cute.Pointer,
            pool: cute.Pointer,
            tokens: Int32,
            num_slots: Int32,
            site_layer_idx: Int32,
            site_layer_stride: Int32,
            max_overlays: Int32,
            stream: cuda.CUstream,
        ):
            total_rows = tokens * Int32(self.streams)
            self.kernel(
                x,
                requests,
                overlay_slots,
                meta,
                scales,
                pool,
                num_slots,
                site_layer_idx,
                site_layer_stride,
                max_overlays,
            ).launch(
                grid=(total_rows, 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x: cute.Pointer,
            requests: cute.Pointer,
            overlay_slots: cute.Pointer,
            meta: cute.Pointer,
            scales: cute.Pointer,
            pool: cute.Pointer,
            num_slots: Int32,
            site_layer_idx: Int32,
            site_layer_stride: Int32,
            max_overlays: Int32,
        ):
            row, _, _ = cute.arch.block_idx()
            thread, _, _ = cute.arch.thread_idx()
            lane, warp = Int32(thread) % 32, Int32(thread) // 32

            allocator = cutlass.utils.SmemAllocator()
            partials = allocator.allocate_tensor(
                Float32, cute.make_layout((4,)), byte_alignment=16
            )
            dots = allocator.allocate_tensor(
                Float32, cute.make_layout((self.max_rank,)), byte_alignment=16
            )

            token_idx = Int32(row) // Int32(self.streams)
            req_idx = Int32(0)
            if not self.single_request:
                req_idx = Int32(requests[Int64(token_idx)])
            slot_val = Float32(0.0)
            if req_idx >= Int32(0) and req_idx < num_slots:
                slot_val = Float32(overlay_slots[Int64(req_idx)])
            vid = Int32(0)
            if slot_val >= Float32(0.5):
                vid = Int32(slot_val + Float32(0.5))

            if vid >= Int32(1) and vid <= max_overlays:
                entry = (vid - Int32(1)) * site_layer_stride + site_layer_idx
                meta_base = Int64(entry) * Int64(4)
                a_off = Int32(meta[meta_base + Int64(0)])
                b_off = Int32(meta[meta_base + Int64(1)])
                rank = Int32(meta[meta_base + Int64(2)])
                c_off_p1 = Int32(meta[meta_base + Int64(3)])
                alpha = Float32(scales[Int64(entry)])
                has_proj = (
                    rank > Int32(0)
                    and alpha != Float32(0.0)
                    and a_off >= Int32(0)
                    and b_off >= Int32(0)
                )
                has_diag = c_off_p1 > Int32(0)
                if has_proj or has_diag:
                    eff_rank = Int32(0)
                    if has_proj:
                        eff_rank = rank
                        if eff_rank > Int32(self.max_rank):
                            eff_rank = Int32(self.max_rank)
                    row_base = Int64(row) * Int64(self.hidden_size)
                    for r in range(eff_rank):
                        b_base = (Int64(b_off) + Int64(r)) * Int64(self.hidden_size)
                        acc = Float32(0.0)
                        for vector in cutlass.range_constexpr((self.hidden_size // 4 + 127) // 128):
                            first = (Int32(thread) + vector * 128) * 4
                            if first < self.hidden_size:
                                for element in cutlass.range_constexpr(4):
                                    col = Int64(first + element)
                                    acc = acc + Float32(x[row_base + col]) * Float32(pool[b_base + col])
                        for stage in cutlass.range_constexpr(5):
                            acc = acc + cute.arch.shuffle_sync_down(acc, offset=16 >> stage)
                        if lane == 0:
                            partials[warp] = acc
                        cute.arch.sync_threads()
                        if thread == 0:
                            total = (
                                Float32(partials[0])
                                + Float32(partials[1])
                                + Float32(partials[2])
                                + Float32(partials[3])
                            )
                            dots[r] = alpha * total
                        cute.arch.sync_threads()

                    c_base = Int64(c_off_p1 - Int32(1)) * Int64(self.hidden_size)
                    for vector in cutlass.range_constexpr((self.hidden_size // 4 + 127) // 128):
                        first = (Int32(thread) + vector * 128) * 4
                        if first < self.hidden_size:
                            for element in cutlass.range_constexpr(4):
                                col = Int64(first + element)
                                val = Float32(x[row_base + col])
                                if has_diag:
                                    val = val * Float32(pool[c_base + col])
                                delta = Float32(0.0)
                                for r in range(eff_rank):
                                    a_base = (Int64(a_off) + Int64(r)) * Int64(self.hidden_size)
                                    delta = delta + Float32(dots[r]) * Float32(pool[a_base + col])
                                x[row_base + col] = BFloat16(val - delta)


    @program_cache(scope="preparation")
    def _compile(hidden_size: int, streams: int, max_rank: int, single_request: bool, device):
        entry = OverlayRowProject(hidden_size, streams, max_rank, single_request)
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=entry,
            cache_key=(hidden_size, streams, max_rank, single_request, device),
        )
        x_ptr = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=8)
        req_ptr = make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8)
        slot_ptr = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
        meta_ptr = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
        scale_ptr = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
        pool_ptr = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        with torch.cuda.device(device):
            return compile_cute(
                entry,
                x_ptr,
                req_ptr,
                slot_ptr,
                meta_ptr,
                scale_ptr,
                pool_ptr,
                Int32(1),
                Int32(1),
                Int32(0),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.overlay_project",
                    2,
                    (hidden_size, streams, max_rank, single_request),
                ),
            )
else:

    def _compile(*args, **kwargs):
        raise RuntimeError("b12x.norm.overlay_project CUDA compilation requires cutlass/cuda.bindings")


def _check(x, requests, overlay_slots, meta, scales, pool, *, site, layer, single_request=False):
    if x.ndim not in (2, 3):
        raise ValueError("Overlay projection x must have shape [tokens, hidden] or [tokens, streams, hidden]")
    if x.dtype != torch.bfloat16:
        raise ValueError("Overlay projection x must be bfloat16")
    tokens = x.shape[0]
    streams = 1 if x.ndim == 2 else x.shape[1]
    hidden = x.shape[-1]
    if tokens <= 0 or hidden <= 0 or hidden % 4 != 0:
        raise ValueError("Overlay projection requires positive tokens and 4-aligned hidden_size")
    if not single_request:
        if requests.ndim != 1 or requests.shape[0] < tokens or requests.dtype != torch.int64:
            raise ValueError("Overlay projection requests must be 1D int64 covering tokens")
    if overlay_slots.ndim != 1 or overlay_slots.numel() < 1 or overlay_slots.dtype != torch.float32:
        raise ValueError("Overlay projection overlay_slots must be nonempty 1D float32")
    if meta.ndim != 4 or meta.shape[3] != 4 or meta.dtype != torch.int32:
        raise ValueError("Overlay projection meta must be int32 [max_overlays, num_sites, num_layers, 4]")
    if scales.ndim != 3 or scales.shape != meta.shape[:3] or scales.dtype != torch.float32:
        raise ValueError("Overlay projection scales must be float32 [max_overlays, num_sites, num_layers]")
    if pool.ndim != 2 or pool.shape[1] != hidden or pool.dtype != torch.float32:
        raise ValueError("Overlay projection pool must be float32 [pool_vectors, hidden]")
    max_overlays, num_sites, num_layers = meta.shape[:3]
    if max_overlays <= 0:
        raise ValueError("Overlay projection requires max_overlays >= 1")
    if type(site) is not int or not 0 <= site < num_sites:
        raise ValueError(f"Overlay projection site {site!r} out of range [0, {num_sites})")
    if type(layer) is not int or not 0 <= layer < num_layers:
        raise ValueError(f"Overlay projection layer {layer!r} out of range [0, {num_layers})")
    tensors = (x, overlay_slots, meta, scales, pool) if single_request else (x, requests, overlay_slots, meta, scales, pool)
    if any(not t.is_contiguous() or t.device != x.device for t in tensors):
        raise ValueError("Overlay projection tensors must be contiguous and on the same device")
    return tokens, streams, hidden, max_overlays, num_sites, num_layers


def query_from_call(
    x,
    requests,
    overlay_slots,
    meta,
    scales,
    pool,
    *,
    site,
    layer,
    max_rank=16,
    single_request=False,
):
    _, streams, hidden, _, _, _ = _check(
        x,
        requests,
        overlay_slots,
        meta,
        scales,
        pool,
        site=site,
        layer=layer,
        single_request=single_request,
    )
    return OverlayProjectQuery(
        hidden_size=hidden,
        streams=streams,
        max_rank=max_rank,
        single_request=single_request,
    )


def reference_apply(
    x,
    requests,
    overlay_slots,
    meta,
    scales,
    pool,
    *,
    site,
    layer,
    max_rank=16,
    single_request=False,
):
    """Exact FP32 reference implementation matching the CuTe-DSL kernel (in-place)."""
    tokens, streams, hidden, max_overlays, _, _ = _check(
        x,
        requests,
        overlay_slots,
        meta,
        scales,
        pool,
        site=site,
        layer=layer,
        single_request=single_request,
    )
    flat = x.view(tokens, streams, hidden)
    num_slots = overlay_slots.numel()
    for t in range(tokens):
        req_idx = 0 if single_request else int(requests[t].item())
        if not (0 <= req_idx < num_slots):
            continue
        slot_val = float(overlay_slots[req_idx].item())
        vid = int(slot_val + 0.5) if slot_val >= 0.5 else 0
        if not (1 <= vid <= max_overlays):
            continue
        a_off = int(meta[vid - 1, site, layer, 0].item())
        b_off = int(meta[vid - 1, site, layer, 1].item())
        rank = int(meta[vid - 1, site, layer, 2].item())
        c_off_p1 = int(meta[vid - 1, site, layer, 3].item())
        alpha = float(scales[vid - 1, site, layer].item())
        has_proj = rank > 0 and alpha != 0.0 and a_off >= 0 and b_off >= 0
        has_diag = c_off_p1 > 0
        if not (has_proj or has_diag):
            continue
        row = flat[t].float()  # [streams, hidden]
        out = row * pool[c_off_p1 - 1] if has_diag else row.clone()
        if has_proj:
            eff_rank = min(rank, max_rank)
            A = pool[a_off : a_off + eff_rank]  # [eff_rank, hidden] fp32
            B = pool[b_off : b_off + eff_rank]  # [eff_rank, hidden] fp32
            dots = (row @ B.T) * alpha  # [streams, eff_rank]
            out = out - dots @ A
        flat[t].copy_(out.to(torch.bfloat16))
    return x


def _run_state(state, x, requests, overlay_slots, meta, scales, pool, *, site, layer):
    if not _HAS_CUTE:
        raise RuntimeError("b12x.norm.overlay_project requires CUDA + cutlass")
    single_request = state.query.single_request
    tokens, streams, hidden, max_overlays, num_sites, num_layers = _check(
        x,
        requests,
        overlay_slots,
        meta,
        scales,
        pool,
        site=site,
        layer=layer,
        single_request=single_request,
    )
    if hidden != state.query.hidden_size or streams != state.query.streams:
        raise ValueError("Overlay projection geometry differs from the prepared kernel")
    if not x.is_cuda or x.data_ptr() % 8 != 0:
        raise ValueError("Overlay projection x must be an 8-byte-aligned CUDA tensor")
    req_ptr_val = x.data_ptr() if single_request else requests.data_ptr()
    run_compiled(
        state.compiled,
        (
            make_ptr(BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Int64, req_ptr_val, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Float32, overlay_slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, pool.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            Int32(tokens),
            Int32(overlay_slots.numel()),
            Int32(site * num_layers + layer),
            Int32(num_sites * num_layers),
            Int32(max_overlays),
            current_cuda_stream(),
        ),
    )
    return x


@torch.library.custom_op("b12x::overlay_project", mutates_args=("x",))
def _overlay_project(
    x: torch.Tensor,
    requests: torch.Tensor,
    overlay_slots: torch.Tensor,
    meta: torch.Tensor,
    scales: torch.Tensor,
    pool: torch.Tensor,
    site: int,
    layer: int,
    handle: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(
        plan_from_handle(handle), "norm.overlay_project", x.device
    )
    _run_state(
        state,
        x,
        requests,
        overlay_slots,
        meta,
        scales,
        pool,
        site=site,
        layer=layer,
    )


@_overlay_project.register_fake
def _fake_overlay_project(
    x: torch.Tensor,
    requests: torch.Tensor,
    overlay_slots: torch.Tensor,
    meta: torch.Tensor,
    scales: torch.Tensor,
    pool: torch.Tensor,
    site: int,
    layer: int,
    handle: int,
) -> None:
    pass


def is_supported(device=None) -> bool:
    """Return True on supported b12x GPUs (SM89, SM120, SM121) with CuTe-DSL."""
    from b12x._lib.gating import default_is_supported

    return default_is_supported(device)


def run(
    x,
    requests,
    overlay_slots,
    meta,
    scales,
    pool,
    *,
    site,
    layer,
    plan,
):
    """Apply in-place per-row low-rank overlay projection to BF16 activations."""
    torch.ops.b12x.overlay_project(
        x,
        requests,
        overlay_slots,
        meta,
        scales,
        pool,
        int(site),
        int(layer),
        plan.handle,
    )
    return x


__all__ = [
    "OverlayProjectQuery",
    "OverlayProjectState",
    "TUNING",
    "is_supported",
    "query_from_call",
    "plan",
    "reference_apply",
    "run",
]
