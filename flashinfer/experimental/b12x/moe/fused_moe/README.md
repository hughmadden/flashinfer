# W4A16 with NVFP4 activation prefill

Expert-presence marking, NVFP4-CSF scale expansion, and deterministic dynamic
route reduction have registered mutating operators. ATen tracing preserves
these launches and their caller-owned outputs for subsequent compilation and
CUDA graph capture. Scale expansion retains its supplied prepared CuTe program;
route reduction uses the current capture stream.

This experimental SM120 path reuses ModelOpt NVFP4 W4A16 weights for
NVFP4 activation GEMMs during prefill. Activation quantization changes model
outputs and requires model quality validation before deployment. The default
remains W4A16.

Use `ActivationSpec(mode="a16", a4_prefill=True)` to retain calibrated A4
prefill on the same packed weight owner. Explicit enablement requires finite,
positive input and intermediate calibration scales and compatible geometry;
invalid preparation or an unavailable requested A4 binding raises an error.
It uses one activation plane and eight warps independently of the A4 environment
controls. `a4_prefill=False` disables the capability.

The default `a4_prefill=None` preserves environment-based preparation:
`B12X_W4A16_A4_PREFILL=1` enables the capability, while absent calibration or a
pair of all-one placeholder scales retains W4A16. The shared input global scale
is the minimum across experts. Intermediate scales remain per expert. Ordinary
A4 weight preparation retains its per-expert scales.

Supported weights use packed ModelOpt NVFP4 with ordinary or compressed
NVFP4-CSF block scales, BF16 input/output, SiLU gating, hidden size divisible
by 256, and intermediate size divisible by 64. FC1 masks the unused half of
a final 128-channel intermediate tile and reads gate/up scale halves from
native packed scale storage. A positive `swiglu_limit` uses
the W4A16 activation contract: clamp the BF16 GEMM gate above the limit and the
up input to the symmetric interval, round SiLU and up to BF16, multiply, then
round the intermediate to BF16 before quantization. Expert maps, input router
weighting, activation-amax collection, and unsupported layouts cannot use A4.

The execution binding accepts `a4_prefill`:

- `True` selects prepared A4 launches.
- `False` or `None` selects W4A16.

Session preparation can fix this choice with
`plan_execution(invocation=FrozenMapping({"a4_prefill": False}))` for A16 or
`True` for A4 prefill, and may pass `"a4_prefill_terms": 1` or `2` (default `1`
for explicit `ActivationSpec.a4_prefill=True`) to select single- or two-plane
residual activation quantization without environment controls. The declared choice
participates in the tuning query
and compilation identity. Binding inherits it when the argument is omitted;
an explicit conflicting choice is rejected. An A16 declaration can tune both
inline CSF and scratch expansion even when the weights retain A4 capability.
Inline is selected only when it wins the workload's tuning race. A4 declarations
retain expanded scales. Omitting the declaration preserves per-binding precision
selection and its conservative inline eligibility.

The caller selects precision from request semantics: prefill may use A4;
decode and speculative verification use A16. Token count does not select
hybrid precision, and `ActivationSpec.a16_max_tokens` does not override an
explicit `a4_prefill=True`. Each call must fit its prepared capacity and
caller-owned scratch buffers. When an exact decode variant lacks the padded
A4 workspace, a composite plan reuses a larger fitting prepared variant in
the same scratch arena. A plan with no fitting A4 variant retains W4A16.

Compressed NVFP4 and MXFP4 scales use `csf_32x2_v1` resident blocks. MoE
preparation exposes `MoeDecodeConfig.csf_inline_scales` as a tuning choice for
compatible FP4 kernels. `False` expands scales into caller-owned native buffers
before compute; small calls expand routed experts and long prefills expand all
experts. `True` reconstructs scales inside the compute kernel's shared-memory
pipeline stages. Both choices read the same resident
payload and preserve native scale bytes, normalization, and arithmetic.

The autotuner measures the complete invocation, including expansion, route
planning, synchronization resets, and reduction. Token capacity is part of the
tuning query. Preparation compiles the candidates and fixes the selected
configuration and programs before CUDA graph capture. Explicit
`MoeDecodeConfig` overrides pin supported choices; incompatible geometry is
rejected during planning. On SM120,
untuned preparation prefers inline scales for moderate routing density and
expansion for tiny calls, compact N64 W4A8, and dense prefill. Inline readers
cover M16/M32 NVFP4 W4A4 and MXFP4 W4A8 tiles, native compact N64 MXFP4 W4A8
micro kernels, and packed W4A16 kernels. Scalar kernels,
M64/M128 activation-quantized tiles, materialized NVFP4 W4A4,
source-native W4A16, dense GEMM, and the optional
W4A16 activation-prefill path consume expanded scales. Unsupported inline
overrides are rejected during planning.

The SM120 defaults select inline from 16 tokens through 16 routed rows per
expert for NVFP4 W4A4 and packed W4A16, and from 8 tokens through 32 routed
rows per expert for noncompact MXFP4 W4A8. These density limits use total routed
rows divided by the declared expert count. NVFP4 switches to M32 at 12 rows
per expert and eligible materialized M128 at 48; noncompact MXFP4 uses M32
from 16 rows per expert and retains its dense M64 crossover. These are untuned
defaults; autotuning retains both supported scale choices, including compact
N64 inline candidates. SM121 retains its device-specific defaults.

M16/M32 inline candidates at routing densities above one tile per expert are
searched only at `B12X_AUTOTUNE_EFFORT=audit`; the default effort omits them.
Resident-grid caps race a power-of-two ladder plus half, three-quarter,
seven-eighth and full rungs up to the cooperative residency bound. The
default effort omits caps below a quarter of the SMs, and on the compact W4A8
path it races the micro kernel only up to 16 tokens and the dynamic kernel only
from 8 tokens; the audit races every rung and both kernels. `off` selects the
heuristic configuration. Effort is captured in the tuning query and does not affect
compiled program identities. Compact MXFP4 W4A8
retains reconstructed K128 scale words across both K64 pipeline steps.

Packed FP4 W4A16 execution searches FC1/FC2 tile pairs, route-block sizes,
and pipeline depths. Explicit launch geometries use packed routing; the
specialized direct kernels remain separate candidates. Mixed-precision
queries retain the launch search of each constituent precision, including
W4A8 resident-grid caps. Benchmark callbacks must time the complete routed
operation, including activation conversion and output reduction.

Eligible compact N64 MXFP4 shards offer direct-route micro kernels through
16 tokens and grouped M16 or M64 compute. M64 FC1 uses M32 arithmetic when a
source tile has at most 32 live rows, while retaining its prepared M64 storage
and launch capacity. Four-lane groups quantize each activated K32 block with
the same BF16 boundary and MXFP8 scale calculation.

Native compact N64 MXFP4 W4A8 uses `fp4_e8m0_k32` weights with intermediate
width congruent to 64 modulo 128. Its micro FC1 tuning controls are
`micro_fc1_tile_n` (64 or 128), `micro_fc1_max_copy_groups` (1 or 2 pending
copy groups), and `micro_fc1_pipeline_stages` (1 or 2). One stage requires
one pending copy group. N128 tiles pair gate/up projections when the prepared
token capacity is 4 through 8. For these paired projections,
`compact_fuse_input_quantization=True` quantizes the input inside FC1; it
requires BF16 I/O, SiLU gating, and hidden size divisible by 256. `False`
uses a separate input-quantization launch. Both support inline or expanded
scales when the corresponding scale layout is available.

`materialized_fc1_cta_budget` sets the compiler's resident-CTA target per SM
and the FC1 launch-grid multiplier to 2 (default) or 3. Three requires dynamic
M16 native compact N64 MXFP4 W4A8 with SiLU gating, hidden size divisible by
256, and inline CSF scales. These controls participate in complete-invocation
tuning and remain fixed during captured replay;
live route counts do not retune or replace the prepared geometry.

Expansion reconstructs each selected expert's scales once per invocation.
Inline reconstruction repeats for every compute tile that consumes those
scales. Inline can reduce memory traffic when many experts are active and each
has few token tiles. With few active experts, expanded scales can remain in L2;
with many token tiles per expert, repeated inline decoding competes with compute
while expansion is amortized. NVFP4 has one scale byte per 16 weights, twice
MXFP4's scale density. Kernel staging, routing distribution, and cache residency
determine whether the saved traffic pays for decoding and synchronization.

The benchmark option `--scale-compression csf_32x2_v1` uses these resident
blocks. `--moe-config '{"backend":"w4a16","route_planner":"internal",
"max_active_clusters":null,"w4a16_route_mode":"packed",
"csf_inline_scales":true}'` forces inline W4A16. Omit `--moe-config` to tune
both choices. `--time-graph-replay` measures the captured invocation, including
scale expansion when selected.

Pre-routed single-op benchmarks default to `--routing-workload mixture`.
The synthetic scenarios cover diffuse expert popularity, concentrated popularity,
and correlated preferences within groups of four tokens. Expert IDs are sampled
without replacement within each token. `--tuning-samples` selects independent
seeds per scenario, and `--routing-samples` selects held-out evaluation seeds.
No recorded model inputs are required. `--routing-workload default` uses the
profile's input generator; individual workload names allow controlled comparisons.

Candidate races minimize the arithmetic mean of invocation latencies across the
synthetic scenarios. Equal scenario weights provide distribution coverage;
they are not measured production traffic frequencies. Invocation-frequency
weights, when known, belong in this arithmetic mean. Geometric mean speedup can
favor a configuration that consumes more total GPU time. Evaluation reports
individual scenarios and their arithmetic mean. Each benchmark process uses a
fresh selection cache so a previous routing distribution cannot supply its winner.

`expand_scales(experts)` expands every NVFP4 expert on the current stream.
A later `bind(..., scales_expanded=True)` skips per-call expansion, except for
micro kernels whose synchronization reset is fused with expansion. Callers
must order expansion after the previous use of shared scale scratch and before
compute. Concurrent execution streams require disjoint scratch or explicit
stream dependencies.

`uses_expanded_nvfp4_scales(plan, num_tokens=..., a4_prefill=...,
route_ids_dtype=..., scales_expanded=...)` reports whether a prepared call has
an expansion consumer. It returns `False` for an inline plan, allowing callers
to skip scale prefetch. The query performs no GPU work.

With `ActivationSpec.a4_prefill=None`, `B12X_W4A16_A4_PREFILL_TERMS=1`
uses one NVFP4 activation plane. A value of `2`
adds an independently quantized residual plane. `B12X_W4A16_A4_PREFILL_WARPS`
accepts `8` (default) or `16`. These controls and the capability flag are immutable
execution-plan inputs and are part of the tuning query. Changing the
environment requires preparing another execution plan. Kernel compilation
retains device-owned callables; replay performs no compilation or tensor
allocation. A4 always applies router weights in the FP32 final sum. Set
`B12X_W4A16_FP32_TOPK_WEIGHTS=1` before importing B12X when comparing with an
A16 baseline that also uses FP32 router weighting.

Run the synthetic quantization-contract and changed-input graph checks on an
SM120 GPU from the FlashInfer repository:

```sh
PYTHONPATH="$PWD:$PWD/flashinfer/experimental/b12x/_compat" \
  .venv/bin/python -m pytest \
  tests/experimental/b12x/moe/test_w4a16_a4_prefill.py -v
```

The two-device ownership check requires two visible SM120 GPUs. These checks
verify the specified lossy arithmetic and replay behavior; they do not measure
model accuracy or serving throughput.
