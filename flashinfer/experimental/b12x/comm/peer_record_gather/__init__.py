"""Prepared byte-exact gathering from addressable peer record storage."""

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="peer_record_gather",
    group="comm",
    api_style="planned",
    entry_points=(
        "PeerRecordGatherQuery",
        "plan",
        "bind",
        "gather",
        "is_supported",
        "InterleavedStageQuery",
        "plan_interleaved_stage",
        "stage_interleaved_records",
        "DedupSliceResult",
        "DedupSliceState",
        "PublishedBufferLayout",
        "RECORD_BYTES",
        "build_published_layout",
        "deduplicate_slice_tokens_reference",
        "ordered_topk_reference",
        "posted_dedup_stage_records",
        "prepare_posted_kernels",
        "published_candidate_exchange",
        "sm89_slow_links_avoided",
        "twin_link_schedule",
    ),
    dtypes=("uint8", "fp8"),
    requires=("triton",),
    provenance=Provenance(
        repo="https://github.com/flashinfer-ai/flashinfer",
        commit="f7e67305a216f12c04ea53af40b4e77e9082ed20",
        paths=("flashinfer/experimental/b12x/moe/fused_moe/_preparation.py",),
    ),
    test_path="tests/experimental/b12x/comm/test_peer_record_gather.py",
    notes="Caller-owned peer pointers and byte records; no collective synchronization.",
)
install_lazy_api(globals(), META)
