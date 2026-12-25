# ltx-2-mlx — Metal and runtime tuning

GPU watchdog mitigation and the `LTX2_*` runtime switches (compute dtype, LoRA mode, sparse attention, Gemma length, load order). Moved from the agent instructions; rules for agents and contributors stay in [AGENTS.md](../../AGENTS.md).

## Metal Watchdog Mitigation

The macOS GPU watchdog (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`, ~10 s per Metal command buffer) trips when:

1. A single command buffer takes too long (one giant lazy-graph dispatch).
2. Many small command buffers queue behind system processes (mds_stores, knowledgeconstructiond, Spotlight, Siri).

LTX-2 mitigates both by inserting `mx.eval` at strategic points so each command buffer is small enough to fit one watchdog window but few enough that queue contention doesn't dominate. These guards apply on **all Apple Silicon Macs** — the previous 48 GB threshold was empirically wrong; M2 Max 64 GB machines exhibit `MTLCommandBufferErrorInternal` (code 14) crashes without them:

- **Gemma forward**: per-layer eval (48 layers × ~100 ms each). Override via `LTX2_GEMMA_EVAL_EVERY=N` (default `1`).
- **TextEmbeddingProjection**: per-output-projection eval (splits the 188160→4096 video matmul from the 188160→2048 audio matmul).
- **Embeddings1DConnector**: per-block eval (8 video + 8 audio blocks).
- **LTX DiT block loop**: eval every `LTX2_DIT_EVAL_EVERY` blocks (default `8`). Splits the 48-block forward into 6 command buffers of ~6 blocks each (~1–2 s/buffer), well within the watchdog window.

Mac Studio / M-series Ultra users who have never seen a watchdog crash may recover full lazy-graph pipelining by setting `LTX2_GEMMA_EVAL_EVERY=0` and `LTX2_DIT_EVAL_EVERY=0`. This disables all eval guards and restores maximum throughput at the cost of watchdog safety on machines where those guards were needed.

### AdaLN dedupe switches (per-token timesteps only)

The per-token AdaLN path deduplicates identical sigma rows into one shrunken
GEMM (bitwise-verified per module by a one-time calibration; the calibrating
call returns the exact reference) and defers the per-token gather into the
blocks. Both are on by default and bit-identical by construction:

- `LTX2_ADALN_DEDUPE=0` — disable the dedupe entirely.
- `LTX2_ADALN_LAZY=0` — keep the dedupe but materialise the gather eagerly
  (the `--low-ram` streamer does this automatically: the lazy carrier cannot
  cross the compiled block, and the compiled block is what keeps the 48
  per-block syncs under the Metal watchdog).
- `LTX2_ADALN_DEDUPE_MIN_ROWS` (default 1024), `LTX2_ADALN_DEDUPE_MAX_FRAC`
  (default 0.5) — thresholds below/above which the dedupe is not attempted.
- `LTX2_ADALN_DEDUPE_DEBUG=1` — log calibration verdicts.

### DiT compute dtype (`LTX2_COMPUTE_DTYPE`)

The DiT runs in float32 by default, although its weights are bf16: the `scale_shift_table`s are
stored F32 and the per-token AdaLN parameters are F32 (the sinusoidal timestep embedding is
float32), so `rms(x) * (1 + scale) + shift` promotes the modulated activations, the residual stream
becomes float32 after block 0, and every projection and attention call follows. Upstream PyTorch
casts the tables to the timestep dtype and runs the whole block in bf16.

`LTX2_COMPUTE_DTYPE=float16` (Python: `LTXModel.set_compute_dtype(mx.float16)`; pipelines apply the
variable when they load a DiT, including `--low-ram`, where `BlockStreamer.bind` casts each block as
it is bound) runs the inside of every attention and feed-forward module in float16: projections,
q/k norms, RoPE and the attention kernel. The residual stream and the AdaLN modulation stay float32,
and the float32 gate multiply promotes each module output back before the residual add. The modules'
float parameters (quantization scales/biases, Linear biases, q/k norm weights) are cast at load:
float16 activations against bf16 scales would promote to float32 inside `quantized_matmul` and gain
nothing. The AdaLN tables keep their F32 dtype. `bfloat16` gives the upstream precision; unset or
`float32` is today's path, untouched. In-place LoRA fusion (`dfr`'s detailing LoRA, `ic-lora`, and the
distilled-LoRA fusion that starts stage 2 of `--two-stage`, `--two-stages-hq` and `a2v`
in `TI2VidTwoStagesPipeline._fuse_distilled_lora`) re-quantizes from a float32 weight; `fuse_loras`
gives the new scales/biases the dtype the old ones had (until that fix they came out float32 on every
path). Every such call site also calls `BasePipeline._recast_after_inplace_fusion()` afterwards, so a
compute dtype set before the fusion is re-applied to whatever the fusion replaced. (`--low-ram` swaps
the streamer to the pre-fused distilled transformer instead and keeps casting at bind time.)

Why float16: on an M1 GPU (no native bf16), int8 `quantized_matmul` at the stage-2 shapes
(17,856 tokens × 4096) runs at 6.6 TFLOPS with float32 activations, 5.8 with bf16 and 8.1 with
float16, and `mx.fast.scaled_dot_product_attention` (32 × 17,856 × 128) at 4.5 / 6.0 / 7.6 TFLOPS.
Measured on an M1 Max 64 GB, 2.5 q8 pack, `--distilled` I2V 576×1024×241, seed 7:

| | stage-2 step | whole render | output vs float32 (one stage-2 forward) |
|---|---:|---:|---|
| float32 (default) | 141 s | 701 s | — |
| `bfloat16` | 136 s | 698 s | rel. L2 6.4e-2, cos 0.99796 |
| `float16` | 107 s | 563 s | rel. L2 1.7e-2, cos 0.99985 |

Float16 margin: on every forward of two full renders (I2V 576×1024×121 and a flat-sky T2V
1024×576×97, all 11 forwards each) the largest value inside any attention/FF op was 2,512, against
float16's 65,504; the residual stream reaches ~14,000, which is why it stays float32. As a guard,
`LTXModel.__call__` checks the output when a compute dtype is set and, if it is not finite, prints
a warning, drops the setting for the rest of the run and recomputes that forward. On a resident model
the recompute is **not** the float32 path: the parameters already cast stay float16-rounded, only the
activations are no longer cast. Under `--low-ram` the `StreamingLTXModel` wrapper owns the setting (the
inner model holds a weak reference to it), so the guard drops it there: later binds stop casting, the
compiled block is retraced, and the recompute rebinds the stored weights, i.e. it is the default path.
0.48 % of the q8 pack's quantization scales are below float16's normal range (they belong to
near-zero weight groups) and lose precision in the cast.

Tests: `tests/test_compute_dtype.py` (tiny int8 model with F32 tables and per-token timesteps, the
production dtype layout): default untouched, which parameters are cast, module output dtypes,
closeness to float32 with float16 closer than bf16, the overflow guard (resident and streamed), streaming
parity, the recast after in-place LoRA fusion (including the two-stage distilled-LoRA call site), env
parsing.

### LoRA mode (`LTX2_LORA_MODE`)

On a quantized pack, fusing a LoRA in place (`apply_loras`) dequantizes each targeted weight, adds
`strength * B @ A` and re-quantizes to the pack's int8 / group 64 (or int4). The re-quantization
error is of the same order as a small LoRA's update. Measured on the LTX-2.5 Ingredients IC-LoRA: the
update is 0.25-3.6 % of the weight's norm and the error 16-216 % of the update itself; on the detailing
LoRA at strength 0.5, three layers: 82 %, 36 % and 194 %. On q8 that error is mostly noise around an
update that is still there (gain 1.0 on synthetic layers). On q4 the update itself is lost (#257): the
weights already sit on the int4 grid, so a change smaller than half a step rounds back. With the LTX-2.5
Colorization IC-LoRA on the q4
pack (288 layers, median update 1.03 % of the weight's norm), a median 17 % of each layer's update
survives, and the render stays gray.

**Default** (variable unset). `ltx_core_mlx.loader.resolve_lora_mode` is the single home of the rule: the
task LoRAs of a call site are applied unfused when at least one layer they target is stored below 8 bits,
and fused otherwise (8-bit and float layers, the same path as before). The width is derived per targeted
layer from the stored shapes and the LoRA's `in_features`, so mixed-precision checkpoints are judged on
the layers the LoRA touches, over all blocks under `--low-ram`. Only shapes are read: the transformer is
not loaded to find out. The distilled LoRA is always fused and does not count. One INFO line gives the
mode and the reason. `LTX2_LORA_MODE=fused` or `unfused` overrides the rule for every task LoRA.

Measured on that render (1024×576×49, `ic-lora --single-stage`, M2 Pro 32 GB): unfused took 802 s against
761 s fused (+5 %) and peaked at 31.5 GB against 30.6 GB (+0.9 GB), and the colours came back (mean
saturation 13.3 against 0.2).

Unfused mode (Python: `ltx_core_mlx.loader.attach_loras`) leaves the weights alone and
turns every targeted linear into an adapter that computes `base(x) + (x @ A^T) @ B^T` (strength
folded into `B` in float32; the ranks of several LoRAs on one layer are stacked). The adapter is the
original layer with `lora_a` / `lora_b` added (its class subclasses the layer's class and shares its
arrays), so the weight names do not change: an in-place fusion that runs later still reaches the
weight under an adapter, and `LTXModel.set_compute_dtype` casts the factors with the other float
parameters of their attention / feed-forward module. The factors are created in the DiT's compute
dtype when one is set (no `_recast_after_inplace_fusion` is needed: no weight was re-quantized), else
kept in the LoRA file's dtype, which the float32 activations promote. `AttachedLoras.detach()` puts
the original module objects back in place, with the same arrays. The handle holds no model memory (weak
references; the replaced layers it keeps are emptied while the adapter holds their parameters), so a
pipeline that frees its DiT with LoRAs attached really frees it. The variable
is parsed once, when the pipeline is built (`BasePipeline.lora_mode`, `"auto"` when unset), so a typo
fails before any work rather than when the first LoRA is attached.

| call site | unfused | notes |
|---|---|---|
| `ic-lora` / `hdr-ic-lora` / `lipdub` task LoRAs (`ICLoraPipeline._fuse_loras`) | adapters | Stage 2 of the legacy distilled path detaches them in place instead of reloading the DiT; a second call replaces them |
| `--dfr` detailing LoRA (`DFRPipeline._attach_detailing_lora`) | adapters | the temporal rounds detach them in place (no DiT reload); the spatial epilogue re-attaches |
| `generate --lora` on a resident DiT (`_pending_loras`) | adapters | the DiT is loaded as usual, then the LoRAs are attached |
| distilled LoRA (stage 2 of `--two-stage`, `--two-stages-hq`, `a2v`; `ic-lora` dev mode) | **fused** | rank 384 / 450 on every block linear: as adapters it would stay resident and add work to every forward |
| `--low-ram` (task LoRAs: `--lora`, IC-LoRAs, detailing LoRA) | adapters on the streamed block | see "Unfused LoRAs under `--low-ram`" below; the distilled LoRA still fuses at bind |

Cost: per adapted layer, `rank * (in + out)` multiply-adds per token against `in * out` for the layer
(rank 128 on a 4096 x 4096 projection: +6 %; on the 4096 x 16384 feed-forward: +4 %), and the factors
stay resident (the LoRA file's size, e.g. 1.3 GB for a rank-128 IC-LoRA in bf16).

**Unfused LoRAs under `--low-ram`** (#192). The streamed pipelines add each task LoRA as a
`BlockLoraSource(fuse=False)` (`streamed_lora_fuse(lora_mode)`, with the resolved mode); `fuse=True`
sources (task LoRAs in fused mode, and always the distilled LoRA) keep the bind-time fusion. Before each forward,
`StreamingLTXModel._sync_lora_adapters` lays out adapters on the shared block for the current
`fuse=False` sources, through `attach_loras` with zero factors: per targeted layer, the sources' ranks
stacked in order, each at its largest rank over all blocks. It acts only when that set changes (a
pipeline adds or drops a source), detaching the previous layout and retracing the compiled block.
`BlockStreamer.bind` then loads each block's factors next to its weights
(`_lora_factors_for_block`): `B` scaled by the strength in float32, zeros where a block has no factors
for a layer or a smaller rank, so the parameter tree and the compiled graph stay fixed. The quantized
weights are bound as stored (no dequantize / re-quantize per bind), and `cast_dtype` casts the
factors with the module's other float parameters. Tests: `tests/test_unfused_lora_streaming.py`
(streamed vs resident `attach_loras` on the tiny model in bf16 and q8, rank padding and a layer
missing from a block, two stacked sources, fused + unfused sources together, clearing the sources
restores the base output and plain layers, compute dtype).

Tests: `tests/test_unfused_lora.py` (adapter vs dense `W + B @ A`; on a q8 layer and on the tiny q8
DiT, fuse + re-quantize vs unfused against a float32 reference; stacking and reverse-order detach;
detach restores the original objects and the exact output; a freed model is not kept alive; weight
names unchanged; compute dtype followed; an in-place fusion still reaches an adapted layer; the
ic-lora / dfr / `--lora` call sites; the q8 default identical to the fusion; env parsing) and
`tests/test_lora_mode_default.py` (the default at every call site, resident and streamed, on q4, q6, q8,
bf16, MXFP4, MXFP8, NVFP4 and mixed packs; overrides; detach; distilled LoRA not counted).

### Block-sparse stage-2 attention (`LTX2_SOL_TAU`)

Opt-in port of NVIDIA's Sol-Attn routing (arXiv 2607.24027; reference code in NVlabs/Sana, `sol-engine` branch,
Apache-2.0) to the video self-attention of the distilled stage 2, the scope NVIDIA's own LTX-2.5 distilled config uses
(`models/ltx25/RTX5090/attention.py`): `attn1` only, block 0 dense, one threshold per stage-2 step.

```bash
LTX2_SOL_TAU=1.0,1.25,1.5 ltx-2-mlx generate --distilled ...   # NVIDIA's values; unset or "off" = dense (default)
```

How it works (`model/transformer/sparse_attention.py`):
- Every head's sequence is cut into 64-token blocks with a query and a key centroid each. A query block attends exactly
  to the key blocks whose centroid score passes `mean + tau * std` of its centroid scores (Sol's "diag" threshold), to
  its neighbours (`|i - j| <= 1`) and, one rule beyond the reference, to the blocks holding the same (h, w) positions
  one latent frame before and after (+0.2 % density). Every other key block enters the same softmax once, as its key
  centroid with a `log(length)` bias and its value mean: `exp(s + ln L) * mean(V) = exp(s) * sum(V)`, Sol's
  length-weighted correction.
- The routing mask is built in MLX; the attention is MLX's own steel flash-attention loop (`steel_attention.h`, BQ=32,
  BK=16, 4 simdgroups) over the routed blocks only, then the centroid tiles. The steel headers come from the installed
  `mlx` and are compiled through `mx.fast.metal_kernel`. `tau = -inf` routes every block and is bit-identical to
  `mx.fast.scaled_dot_product_attention` at head_dim 128 in float16, bfloat16 and float32. `kernel_available(dtype)`
  checks the kernel once per dtype, the first time a call in that dtype would run sparse, on the variant a real call
  builds (9 blocks, so every array input is in device memory: `mx.fast.metal_kernel` passes inputs with fewer than 8
  elements in `constant` memory, which is another kernel). If it fails to build or does not match dense attention,
  a warning is printed once for that dtype and its calls stay dense.
- `LTXModel.set_sparse_attention(state)` attaches one `SparseAttentionState` to `attn1` of blocks 1 and up. Each forward
  calls `state.prepare(timestep, video_positions)`: the tau is picked by matching the forward's sigma against the
  stage-2 table (so tiles, guidance passes and the float16 overflow guard's recompute all get their step's tau; a sigma
  outside the table runs dense), and the latent frame size is the leading run of tokens sharing the first token's time
  (appended conditioning tokens, e.g. DFR's reference, do not change it). Calls with an attention mask, an STG
  perturbation, cross-attention, or fewer than 4096 tokens stay dense.
- `DistilledPipeline._stage2` turns it on around the stage-2 loop and off afterwards (also on error), so it covers
  the stage 2 of every pipeline built on it: `generate --distilled`, `generate --dfr`, `a2v --distilled`, `a2v --dfr` and
  `extend --distilled`. Stage 1, the DFR temporal rounds and spatial epilogue, and
  the other pipelines (single-stage `retake --distilled` included) are untouched. Under `--low-ram` the streamed model attaches the state to whichever block is bound
  and runs the eager shared block while it is on (the compiled block would replay the tau and routing of the step it
  was traced on).

Measured on an M1 Max 64 GB (MLX 0.32.2, 2.5 q8 pack), `LTX2_SOL_TAU=1.0,1.25,1.5` against unset, same command and
seed, one run per arm (stage 1 is the same work in both arms and took the same time):

| run | stage-2 tokens | stage-2 step, dense → sparse | whole render | peak footprint |
|---|---:|---:|---:|---:|
| `--distilled` I2V 576×1024×241, `LTX2_COMPUTE_DTYPE=float16` | 17,856 | 103 → 81 s (−21 %) | 534 → 470 s (−12 %) | 39.8 → 40.3 GB |
| same, default compute (float32) | 17,856 | 139 → 105 s (−24 %) | 684 → 583 s (−15 %) | 40.8 → 42.0 GB |
| `--distilled` I2V 1088×1920×121, float16 | 32,640 | 238 → 153 s (−36 %) | 1148 → 890 s (−22 %) | 53.2 → 53.4 GB |
| `--dfr` I2V 576×1024×121, float16 | 14,400 | 76 → 64 s (−16 %) | 374 → 339 s (−9 %) | 40.7 → 40.4 GB |
| `--distilled --low-ram` I2V 576×1024×121, float16 | 9,216 | 46 → 41 s (−11 %) | 262 → 246 s (−6 %) | 25.1 → 25.1 GB |
| `--distilled` T2V 1024×576×121, float16 | 9,216 | 43 → 36 s (−16 %) | 241 → 222 s (−8 %) | 25.6 → 25.9 GB |

The gain grows with the token count because only the attention gets cheaper (feed-forward, cross-attention and the
projections are untouched). One attention call on real stage-2 q/k/v (28,160 tokens,
float16): dense 1.72 s, every block routed 1.78 s (bit-identical), `tau = 1.0 / 1.25 / 1.5` ×4.1–4.9 / ×5.0–6.1 /
×5.9–7.7, at 16–20 % routed density for `tau = 1.0`.

Quality, sparse against the dense render of the same seed (evals suite: ArcFace to the start image, Whisper WER,
SyncNet LSE-C, background warping error after optical flow):

| run | PSNR / SSIM | ArcFace median, dense / sparse | WER, dense / sparse | LSE-C, dense / sparse | background warp ×1000, dense / sparse |
|---|---:|---:|---:|---:|---:|
| I2V 576×1024×241, float16 | 30.3 dB / 0.924 | 0.62 / 0.56 | 0 / 0 | 3.22 / 3.25 | 0.093 / 0.103 |
| same, float32 | 30.8 dB / 0.927 | 0.64 / 0.59 | 0 / 0 | 3.25 / 3.42 | 0.096 / 0.098 |
| I2V 1088×1920×121 | 31.7 dB / 0.954 | 0.55 / 0.53 | 0 / 0 | 5.60 / 5.87 | 0.243 / 0.262 |
| `--dfr` 576×1024×121 | 32.3 dB / 0.938 | 0.73 / 0.64 | 0.06 / 0.06 | 0.80 / 0.78 | 0.158 / 0.180 |
| `--low-ram` 576×1024×121 | 30.8 dB / 0.925 | 0.67 / 0.66 | 0 / 0.06 | 0.53 / 0.65 | 0.138 / 0.137 |
| T2V 1024×576×121, flat wall and sky | 42.5 dB / 0.993 | — | — | — | 0.023 / 0.024 |

In these runs frames look the same; the differences are in fine, moving detail (strands of hair, the timing of a
breaking wave), with no block artifacts on flat areas.

**The content can change too, in text to video at least.** On quiet scenes (3 prompts × 3 seeds, 2.5 q4 pack, float16,
576×1024×121, 9,216 stage-2 tokens, `1.0,1.25,1.5`), 5 of 9 sparse renders had an object that the dense render of the
same seed did not have, or lacked one. In 4 of them the added object was a copy of the prompt's subject: a second cat,
a second boat, one more apple. It stayed for the whole clip. PSNR does not show it: 34.6 dB with the second cat, 33.5 dB
on a pair with the same objects.

The first stage-2 step causes it. It runs at sigma 0.909, where part of the content is still open (the dense stage 2 also
changes objects of the stage-1 preview). With the second cat, that step alone was enough to add it, and `0.5` on every
step did not remove it. A dense first step did, on the three scenes tried (37.7–41.4 dB), and kept most of the gain: the
three stage-2 steps took 235 s dense, 199 s sparse and 207 s with a dense first step (M2 Pro). A very negative
threshold routes every block, so this needs no other option:

```bash
LTX2_SOL_TAU=-1000,1.25,1.5 ltx-2-mlx generate --distilled ...   # first stage-2 step dense
```

Use it, or leave the setting unset, when the number of objects matters or when a render must match a dense one. This is
a limit of the method, not of the port: on q/k/v from such a render, NVIDIA's own Metal kernel gives the same output
within 0.1–0.7 %, against 5–24 % between sparse and dense.

Sparse attention costs some identity against the start image (ArcFace 0.01–0.09 lower): later frames see the
conditioning frame only through its centroids. Keeping the first latent frame exact for every query (a "sink") recovered
a third to all of that, but made a stage-2 step up to 8.5 % slower (166 s instead of 153 s at 32,640 tokens) and raised
the background warping error in three of five I2V runs, with no visible difference in the clips, so it is not included.

Tests: `tests/test_sparse_attention.py` (kernel vs dense at `tau = -inf` and vs a plain-MLX Sol reference at finite
tau, routing rules, sigma-to-tau selection, the frame size, the module guards, the model and streamed wiring, the
pipeline switch, env parsing, the unavailable-kernel fallback).

### `LTX2_GEMMA_MAX_LENGTH`

Caps the padded Gemma sequence length (default `1024`). Reducing to `512` halves Gemma forward time but **shifts left-padded RoPE positions away from the LTX training distribution** — quality risk. Use only as a last resort on heavily contended systems.

```bash
LTX2_GEMMA_MAX_LENGTH=512 ltx-2-mlx generate --two-stage ...
```

### Pipeline-load ordering

The fix that actually unblocked production-quality generation was `1a30f74`: every pipeline's `load()` method previously called `_load_text_encoder()` to load Gemma → free → load DiT, but the wrapping `generate_*()` methods had ALREADY encoded the prompt and freed Gemma BEFORE calling `load()`. Loading Gemma twice (7.5 GB mmap each time) right before the 10 GB DiT thrashed the Metal heap and caused the watchdog crash. The text encoder lifecycle now lives entirely in `generate_*()` methods; `load()` no longer touches Gemma.
