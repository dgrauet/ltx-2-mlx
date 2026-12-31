# ltx-2-mlx — Pipeline internals

How the two-stage, IC-LoRA, HDR IC-LoRA pipelines, block streaming and modality tiling work. Moved from the agent instructions; rules for agents and contributors stay in [AGENTS.md](../../AGENTS.md).

## Two-Stage Pipeline (T2V / I2V)

Two-stage pipeline for higher-resolution generation. Requires the dev model + distilled LoRA (`dgrauet/ltx-2.3-mlx-q8`).

### Architecture (matching reference)

- **Stage 1**: Dev model + CFG guidance at half resolution
  - `--two-stage`: Euler sampler (`guided_denoise_loop`)
  - `--two-stages-hq`: res_2s second-order sampler (`res2s_denoise_loop` with guidance)
  - Dynamic sigma schedule via `ltx2_schedule` (default 30 steps standard, 15 HQ)
  - Optional I2V conditioning (re-encoded at half-res)
- **Stage 2**: Dev + distilled LoRA fused, no CFG: Euler on `--two-stage`, res_2s on `--two-stages-hq` (as upstream; two forwards per step)
  - `STAGE_2_SIGMAS` (default 3 steps)
  - I2V conditioning re-encoded at full resolution
  - Denormalize → neural upsampler 2x → re-normalize before Stage 2
  - Audio: on `--two-stage`, stage 2 keeps stage 1's audio as a frozen conditioning stream (upstream v1.4.0 `freeze_audio=True`, #173); `--refine-audio` (`refine_audio=True`, upstream v1.5.0) re-noises it at the first stage-2 sigma, denoises it with the video and ships stage 2's audio (2.5 q8, 640×384×121, `--stg-scale 0 --low-ram`, seed 5, a
    speech prompt: same time, 1322 vs 1330 s, peak footprint 23.2 vs 22.8 GB; the same pauses at the same times, audio
    −16.0 vs −17.9 dB RMS; the video changes too, 22.6 dB PSNR, since stage 2 no longer sees a frozen track); on `--two-stages-hq` stage 2 re-noises the stage-1 audio and refines it with the video, as upstream does

### Critical Implementation Details

- **Dev model required**: The distilled model produces flat/low-quality output at half resolution without CFG. Two-stage always uses the dev model.
- **Upsampler denorm/renorm**: Same as IC-LoRA — the neural upsampler operates in un-normalized latent space. Without denorm/renorm, Stage 2 produces grid artifacts.
- **Stage 2 dims from upscaled shape**: `H_full = H_half * 2`, not `compute_video_latent_shape(height)`, to avoid RoPE shape mismatch.
- **Decoders loaded on-demand**: VAE decoder + audio + vocoder loaded in `generate_and_save()` after freeing DiT, keeping peak memory under 32GB.
- **Text encoding before DiT**: In low_memory mode, Gemma is loaded → encode prompt + negative prompt → free Gemma → load DiT. Both positive and negative embeddings must be materialized before freeing.
- **res_2s + guidance**: `res2s_denoise_loop` accepts optional `video_guider_factory`/`audio_guider_factory` for CFG/STG/modality guidance. Each res_2s step does 2 model evaluations (substep + step), each with full guidance passes.
- **Memory budget (32GB Mac)**: 33 frames at 480x704 with CFG-only (2 forward passes per step). STG adds a 3rd pass and may not fit.

### Key Files
- `ti2vid_two_stages.py` — `TI2VidTwoStagesPipeline` (Euler + CFG, extends `BasePipeline`)
- `ti2vid_two_stages_hq.py` — `TI2VidTwoStagesHQPipeline` (res_2s + CFG, extends `TI2VidTwoStagesPipeline`)
- `utils/samplers.py` — `res2s_denoise_loop` (with guidance support), `guided_denoise_loop`
- `scheduler.py` — `ltx2_schedule`, `STAGE_2_SIGMAS`

### TeaCache (opt-in stage 1 acceleration)

Timestep-aware residual caching (Liu et al., *Timestep Embedding Aware Cache*) for `TI2VidTwoStagesPipeline.generate_two_stage`. Engine lives in `mlx-arsenal>=0.2.4` (`TeaCacheController`); LTX-2-specific calibrated coefficients + threshold live in `ti2vid_two_stages.py` (`LTX2_TEACACHE_COEFFICIENTS`, `LTX2_TEACACHE_THRESH`).

```python
pipeline.generate_and_save(
    prompt=...,
    enable_teacache=True,  # default False
    teacache_thresh=0.5,  # optional override
)
```

Equivalent CLI flag (works on `--two-stage`, `--two-stages-hq` and `a2v`, whose stage 1 is the same Euler + CFG loop and reuses the Euler coefficients via `TI2VidTwoStagesPipeline._make_stage1_teacache`; ~1.30× at 30 steps on a2v, where the default `stg_scale=1.0` also caches the STG pass; refused on LTX-2.5 packs):

```bash
ltx-2-mlx generate --prompt "..." --two-stage -f 97 --frame-rate 24 --enable-teacache -o out.mp4
ltx-2-mlx generate --prompt "..." --two-stages-hq -f 97 --frame-rate 24 --enable-teacache --teacache-thresh 1.0 -o out.mp4
```

The HQ path uses the res_2s sampler, which does two model evaluations per outer step (stage 1 at `sigma`, stage 2 at the substep after SDE noise injection). The TeaCache decision is made **once per outer step** on stage 1's gate signal; on skip both stages reuse cached residuals via `block_stack_override`. Cache payload shape: `{"stage1": {cond: (v,a), uncond: (v,a), ...}, "stage2": {...}}`.

Decision per step is made on **block 0's modulated input** of the conditioned pass; on skip, the entire transformer block stack is bypassed (head + prelude still run). With CFG enabled (default), residuals are cached as a per-pass dict (`{"cond": (v,a), "uncond": (v,a)}`) so all guidance passes skip together.

**Calibration**: 5-prompt × 30-step run on a fresh host (commit `245fd5f`). The robust fitter (`scripts/fit_teacache_poly.py`) picked degree 1 — higher degrees are non-monotone on the observed delta range. Polynomial: `y = 1.364 * x + 0.409`.

**Empirical speedup** (seed 81647281, 480×704×97, MLX bf16 q8):
- Baseline: 1374s
- TeaCache (thresh=0.5): 942s — **1.46x speedup, 31% time saved**, visually validated.

**HQ (`--two-stages-hq`) speedup** (seed 81647281, 384×576×65, MLX bf16 q8,
HQ-specific calibrated coefficients in `ti2vid_two_stages_hq.py`):
- Baseline: 1370s
- TeaCache (thresh=1.0): 768s — **1.78x speedup, 44% time saved**

HQ outperforms Euler in raw speedup because:
- Pearson correlation between input and output L1 deltas is 0.62 on
  res_2s (vs 0.41 on Euler) — the polynomial is more predictive.
- res_2s does 2 forwards/step, so each skipped step saves ~2x what an
  Euler skip saves.
- Threshold 1.0 lands at the "cliff" in HQ skip-rate-vs-threshold; ~50%
  of interior steps skip in practice.

Calibration is **scheduler-specific** — Euler coefficients (calibrated
on `guided_denoise_loop`) produce ~0% skip on `res2s_denoise_loop` and
vice versa. Use `scripts/calibrate_teacache.py --two-stages-hq` to recalibrate
res_2s, and edit `LTX2_HQ_TEACACHE_COEFFICIENTS` /
`LTX2_HQ_TEACACHE_THRESH` in `ti2vid_two_stages_hq.py`.

**Same seed, different sample.** TeaCache skips steps early in stage 1, where the layout is decided, so a TeaCache render is **not** a faster copy of the plain render at the same seed. On unanchored T2V it comes out as a different scene: different subject, outfit and framing (2.3 q8, 384×576×25, seed 5, default thresh: SSIM 0.70 `--two-stage`, 0.73 `--two-stages-hq`). Anchors limit the drift: the former `keyframe` pipeline (two end anchors) kept both anchors and diverged in between (SSIM 0.74). A tight a2v close-up keeps the same face and framing (SSIM 0.89), and its lip-sync follows the speech/silence pattern exactly like the plain render. A wide a2v shot changes composition entirely. Each render is clean on its own. Don't use TeaCache to preview a seed you intend to finish without it.

**Tuning**: thresh 0.5 is the conservative default. Push higher for more skip / more speed, with quality risk:
- thresh 1.0 → ~55% skip, ~2× speedup expected
- thresh 1.5 → ~69% skip, ~3× expected, quality drift visible

LTX-2 stage 1 has weak per-step input/output L1 correlation (Pearson 0.41) and high mean output drift (~0.56), which is why thresholds are nettement higher than upstream DiTs (HunyuanVideo 0.15, Flux 0.4).

**Key files**:
- `mlx_arsenal.diffusion.TeaCacheController` (engine)
- `ti2vid_two_stages.py:LTX2_TEACACHE_COEFFICIENTS` (calibration constants)
- `scripts/calibrate_teacache.py` (calibration runner — saves raw deltas in JSON)
- `scripts/fit_teacache_poly.py` (offline robust polyfit; tries deg 1-N, picks lowest stable)
- Hooks in `transformer/model.py` (`tap` + `block_stack_override` on `LTXModel.__call__`)
- `samplers.py:guided_denoise_loop` (`teacache=` kwarg with per-pass `_run_pass` dispatcher)

**Re-calibration**: run on fresh host. ~22 min/prompt × 5 prompts ≈ 1h45. Then `python -m ltx_pipelines_mlx.scripts.fit_teacache_poly <calibration.json>` to validate stability and produce a paste-ready snippet.

## IC-LoRA Pipeline

Two-stage pipeline for control-conditioned video generation using official Lightricks IC-LoRAs.
Uses the distilled model (no CFG) with LoRA applied for Stage 1 only (fused, or unfused on packs below 8 bits: [LoRA mode](metal-and-runtime.md#lora-mode-ltx2_lora_mode)).

### Supported IC-LoRAs

| LoRA | HuggingFace | Control Types | ref_downscale |
|------|-------------|---------------|---------------|
| Union Control | [Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control) | Canny edges, depth maps, human pose | 2 |
| Motion Track | [Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control) | Colored spline trajectories (BGR) | 2 |

### Pipeline Flow

1. **LoRA resolution**: `_resolve_lora_path()` downloads from HuggingFace if needed
2. **Metadata**: `reference_downscale_factor` read from LoRA safetensors metadata
3. **Text encoding**: Gemma + connector, freed before loading DiT
4. **Stage 1**: Load DiT + fuse LoRA + VAE-encode control video at ref resolution + denoise (8 steps)
5. **Upscale**: Denormalize → neural upsampler → re-normalize (VAE encoder per-channel stats)
6. **Stage 2**: Reload **clean** transformer (no LoRA) + denoise (3 steps, distilled sigmas)
7. **Decode**: Free DiT, load decoders on-demand, stream video+audio

### Critical Implementation Details

- **Memory**: Decoders (VAE decoder, audio, vocoder) loaded on-demand in `generate_and_save()`, NOT during `generate()`. This keeps peak memory under 32GB.
- **Stage 2 clean transformer**: After Stage 1, the LoRA-fused transformer is deleted and a fresh distilled transformer is loaded (an unfused LoRA is detached in place, without a reload). Matches reference's separate `ModelLedger`s.
- **Upsampler denorm/renorm**: The neural upsampler must receive denormalized latents (`vae_encoder.denormalize_latent()` before, `normalize_latent()` after). Without this, Stage 2 produces garbage.
- **Reference resolution**: Must be 32-aligned for VAE encoder. Computed via `compute_video_latent_shape(num_frames, h // scale, w // scale)` then `* 32`.
- **Half-res dims floored to mult-32** (0.14.17): `gen_h = (height//2//32)*32` — raw `height//2` crashed the VAE encoder's `space_to_depth` for non-mult-64 targets with `--image` (incl. default 480). Latent-neutral; output snaps down at non-mult-64 dims (requested 480 high → 448 out).
- **Stage 2 positions**: Derived from actual upscaled dims (`H_half * 2`, `W_half * 2`), not target `height/width` (which may round differently).
- **Motion Track BGR**: Control videos use BGR channel order (matches IC-LoRA training format).
- **LoRA key remapping**: Uses `LTXV_LORA_COMFY_RENAMING_MAP` (ComfyUI/diffusers → MLX keys). All 480 LoRA targets match model keys.

### Key Files
- `ic_lora.py` — `ICLoraPipeline` (extends `BasePipeline`)
- `conditioning/types/reference_video_cond.py` — `VideoConditionByReferenceLatent`
- `conditioning/types/attention_strength_wrapper.py` — `ConditioningItemAttentionStrengthWrapper`
- `loader/fuse_loras.py` — LoRA weight fusion with quantization support
- `loader/sd_ops.py` — `LTXV_LORA_COMFY_RENAMING_MAP`

## Block Streaming (`--low-ram`)

Stream transformer blocks from a memory-mapped safetensors file so peak Metal memory stays at ~one block instead of ~num_layers blocks. MLX-native equivalent of upstream PyTorch's CUDA-stream-based block_streaming, but ~10x simpler (~250 lines vs ~840) because the upstream "CPU pinned + GPU pool" model doesn't apply to Apple Silicon's unified memory.

### How it works

Three pieces combine to make per-block streaming work without tripping the macOS Metal "Impacting Interactivity" watchdog:

1. **`mx.set_cache_limit(0)`** in pipeline `__init__`: tells MLX to immediately return freed Metal buffers to the OS instead of keeping them in a heap. Without this, MLX retains "recently freed" buffers and the page-cache can't evict mmap'd safetensors pages between forwards.

2. **`mx.compile(shared_block, inputs=shared_block)`** in `StreamingLTXModel`: pre-compiles the shared block forward. The `inputs=block` annotation tells the compiler that the block parameters can vary between calls — `streamer.bind()` rebinds weights without invalidating the compiled graph. Compiled kernels dispatch fast enough that 48 sequential `mx.eval` syncs no longer trip the watchdog.

3. **Per-block `mx.eval` sync** inside `LTXModel.__call__` when `block_provider` is set: forces the lazy compute graph to materialize between blocks so the previous block's weights become evictable. Without sync, the graph holds refs to all 48 blocks within one forward.

The pipeline drops `transformer_blocks[1:]` before quantization so only block 0 is materialized; quantization scales/biases for that one block fit in ~430 MB (q8) / ~875 MB (bf16). The streamer rebinds block i's weights into block 0 for each forward iteration.

### Empirical

LTX-2.3 q8 distilled, 48 blocks, Nv=192 (256x384x9 frames):
- Without streaming: peak Metal ~10-12 GB (transformer alone).
- **With `--low-ram`: peak Metal ~2.76 GB** (after Gemma freed). ~75% reduction.
- Latency: ~5% slower per step (compile overhead).

LTX-2.3 bf16 distilled, 480x704x33: confirmed runs end-to-end on M2 Pro 32 GB. Without streaming this would OOM (44 GB transformer alone).

### Coverage

`--low-ram` is supported and end-to-end-validated on:
- `generate` (one-stage T2V/I2V)
- `generate --two-stage` (Euler + CFG)
- `generate --two-stages-hq` (res_2s + CFG)
- `generate --distilled` and `generate --dfr` (the DFR detailing LoRA attaches as a `BlockLoraSource`)
- `a2v` (audio-to-video) and `a2v --distilled` (`a2v --dfr` is wired the same way, not validated under `--low-ram`)
- `ic-lora` (control video conditioning, via bind-time LoRA fusion, or unfused on packs below 8 bits)
- `hdr-ic-lora` (HDR LoRA as a `BlockLoraSource`)
- `retake` / `extend` (dev model + CFG; mirrors upstream RetakePipeline's `offload_mode`), `retake --distilled` and `extend --distilled`

`lipdub` inherits the `ic-lora` path (its LoRA attaches as a `BlockLoraSource`). Validated on 2.3 q8 with the DubIt LoRA (576×320, 73-frame speaking reference, seed 5): 334 s streamed vs 305 s resident, 42.6 dB between the two outputs (measured when the compiled block still rounded the attention gate differently, see Limitations); at this small size the run's peak footprint (13.4 GB both) is set by text encoding, not the transformer.

Validated runs on M2 Pro 32 GB:
- bf16 HQ at 480x704x97 (4 sec): 49:38 — would OOM without streaming.
- q8 HQ at 480x704x97 (4 sec): 44:38.
- q8 one-stage 480x704x33 (1.3 sec): 2:31.

For two-stage / HQ / `a2v` (dev path) at default LoRA strength 1.0, the Stage 1 → Stage 2 transition swaps the streamer from ``transformer-dev.safetensors`` to the pre-fused ``transformer-distilled.safetensors`` (mlx-forge produces this at LoRA strength 1.0) and loads that file's resident (non-block) weights too (`StreamingLTXModel.swap_checkpoint`). Until that fix stage 2 ran the distilled blocks with the dev model's AdaLN and input/output projections, which differ on both generations (2.3: all 58 resident tensors; 2.5: 28 of 59). Measured (M2 Pro 32 GB, 2.5 q8, `--two-stage --low-ram --no-audio`, 768×512×25, 10 stage-1 steps, seed 5) against dev + distilled LoRA fused at bind (`--distilled-lora-strength 0.9999`, upstream's stage-2 model): 35.7 dB after the fix, 27.2 dB before (the framing shifted), same time (272 s). For custom ``--distilled-lora-strength`` (or any non-1.0 strength), the streamer keeps the dev model and attaches a ``BlockLoraSource`` that fuses the LoRA delta at each ``bind()`` (dequantize → ``W + B @ A * strength`` → re-quantize for q4/q8); its resident factors (AdaLN, projections) are applied to the resident weights (#235).

For `ic-lora`, each control LoRA is attached as a ``BlockLoraSource`` to the streaming wrapper instead of being fused in-place at load time. Stage 2 just clears the source list rather than reloading the whole transformer.

`mx.compile` cannot trace `BatchedPerturbationConfig` (the dataclass passed for STG / modality-isolation passes), so `StreamingLTXModel.__call__` falls back to the eager block whenever ``perturbations`` is non-None. Eager + per-block sync still works thanks to `set_cache_limit(0)`.

### Limitations

- Bind-time fusion at custom strength is slower than the strength-1.0 swap path: dequantize + re-quantize for every linear in every block, every step. ~50ms per linear × ~50 linears × 48 blocks × num_forward_passes. For 30 stage-1 steps this adds noticeable wall-clock. For typical strengths between 0.8 and 1.2 the strength-1.0 swap output is visually indistinguishable, so prefer it when possible.
- The compiled block gives the bits of the eager one: a streamed render is identical to a resident one. This relies on keeping every function whose rounding depends on its kernel out of `mx.compile`'s fused kernels: the attention gate's `sigmoid` sits between two layout ops for that reason (fused, it differed by 1 fp32 ULP, which the 2.5 ancestral sampler amplified to 23-24 dB between the two renders). `tests/test_compiled_block_bits.py` checks it at the model's head sizes; for sizes without a dedicated MLX attention kernel (the tiny models of `tests/test_block_streaming.py`) the attention itself differs by about 1 ULP.

### Key Files

- `loader/block_streaming.py` — `BlockStreamer` (mmap'd safetensors + per-block key map + bind with eviction + auto-reload) and `StreamingLTXModel` (drop-in wrapper).
- `model/transformer/model.py` — `block_provider` parameter on `LTXModel.__call__` + per-block sync.
- `_base.py` — `BasePipeline.low_ram_streaming` constructor flag wired to `--low-ram` CLI.
- `tests/test_block_streaming.py` — 7 unit tests covering bind, block_provider hook, wrapper, eviction + auto-reload, bind-time LoRA fusion.

## Modality Tiling (`--tile-frames N --tile-spatial M`)

Splits the patchified video token sequence into spatial+temporal tiles so each tile is denoised independently, then blends results back with trapezoidal weights. Tackles a different memory bottleneck than block streaming:

- **Block streaming**: caps **weight memory** (transformer params).
- **Modality tiling**: caps **activation memory during forward**, dominated by the O(N²) attention scores tensor.

For long / HD videos, attention activations can exceed working-set even with weights streamed. Tiling splits N into N/k per tile so peak attention memory drops by ``k²``.

### Why on Apple Silicon

Per-layer attention scores tensor size scales with token count squared:

- 480x704x33 (Nv=1650): ~350 MB / layer.
- 480x704x97 (Nv=3168): ~1.3 GB / layer.
- 720x1280x97 (Nv≈9000): ~10 GB / layer.
- 1080p 8s+: doesn't fit any current Apple Silicon.

For the latter targets, ``--tile-spatial 2`` (4 spatial tiles) cuts attention activation by 4x. Combined with ``--low-ram`` (weights ~3 GB), 1080p / 8s+ inference becomes feasible on Mac Studio 64-128 GB.

### Architecture

Mirrors upstream ``ltx_core.modality_tiling.VideoModalityTilingHelper`` API verbatim:

- ``Modality`` dataclass (``model/transformer/modality.py``): bundles latent + sigma + timesteps + positions + context + masks. The canonical input/output type for tiling helpers.
- ``VideoModalityTiler(tiling, latent_shape, seams=())``: ``seams`` (interior latent frames) cut the temporal split on those cells with a rectangular mask — the lead-in is context only and the earlier tile keeps the seam cell (upstream ``seam_split`` / ``split_at_seams``); without interior seams or with one frame tile it keeps the count split with trapezoid ramps.
- ``VideoModalityTiler.tile_modality(modality, tile, normalize_positions=True) -> (Modality, TilingContext)``: slices token-level state to a tile (keep indices + per-cond-token blend weights ``1 / tiles keeping it``, from one keep table per call); ``normalize_positions`` subtracts the tile's generated interval start (upstream).
- ``TiledLTXModel(inner, tiler, normalize_positions=False)``: the ``--tile-*`` wrapper keeps positions global (default); the DFR spatial epilogue uses ``True`` like upstream.
- ``VideoModalityTiler.blend(tile_output, tile, ctx, output=None)`` accumulates the tile contribution into the full token buffer with trapezoidal blend masks at overlaps.
- ``TiledLTXModel`` wraps ``LTXModel`` (or ``StreamingLTXModel``); intercepts ``__call__``, builds Modality from kwargs, iterates tiles, blends video output, averages audio output across tiles. Pipelines stay unchanged.

### Position layout divergence (documented)

Upstream uses ``(B, num_axes, T, 2)`` interval positions per token; we use ``(B, T, num_axes)`` midpoints (consistent with the rest of our codebase). A conditioning token is kept by a tile iff its midpoint lies in the **closed** extent of the tile's exact generated intervals (temporal ``[max(0, 8f0−7), 8(f1−1)+1)/fps`` with the causal fix, fps from the frame-0 midpoint ``0.5/fps``; spatial 32-px cells), or its time is negative. For every token lattice we append — 1-frame keyframes / slots, 32-px cells, ×2 reference cells, 8-frame reference latents — this equals upstream's ``start < tile_end and end > tile_start`` exactly; it would differ for a reference ``downscale_factor >= 3`` or multi-frame keyframe tokens (no current caller). Before the fix the test used the generated tokens' midpoints as the extent, which dropped keyframe tokens on a tile's last seam and on the canvas's last frame, so conditioned ``generate --tile-*`` renders (keyframe anchors / slots, DFR references) change; unconditioned ones are byte-identical (e2e, 2.5 q8 `--distilled --tile-frames 2` 512×768×49: sha identical to main; with `--image … 48 1.0` — an anchor on the last frame — frame 48 matches the anchor at 38.4 dB vs 23.6 dB on main, where the tiler had dropped it). ``split_by_count`` now raises when the tile size is ``<= overlap`` (upstream guard): very small latents with ``--tile-*`` error instead of silently running untiled.

### CLI

| Flag | Default | Effect |
|------|---------|--------|
| `--tile-frames N` | 1 | Number of temporal tiles |
| `--tile-spatial M` | 1 | Number of spatial tiles per axis (M*M total) |
| `--tile-overlap K` | 2 | Token-grid overlap between tiles. Larger overlap = smoother blend but more redundant compute |

Total tiles = ``N * M * M``. Default ``1*1*1`` = no tiling.

Coverage: ``generate`` only (one-stage / ``--two-stage`` / ``--two-stages-hq`` / ``--distilled`` / ``--dfr``), via ``TI2VidTwoStagesPipeline.tile_count``. ``a2v``, ``ic-lora`` and ``hdr-ic-lora`` don't read ``tile_count``, so their CLIs don't register the ``--tile-*`` flags (they used to accept and silently ignore them).

### Tradeoff

Tiling adds wall-clock overhead (each tile is a separate model forward + kernel dispatch). On 32 GB Mac at typical Nv (1650-3168), tiling overhead dominates over memory benefit — use ``--low-ram`` alone. On Mac Studio 64-128 GB targeting 1080p / 8s+ where attention activations OOM otherwise, tiling unblocks the run at the cost of ~2-3x latency.

Validation: with conservative config (``--tile-frames 2 --tile-overlap 4`` on 480x704x33), output is **PSNR 228 dB / bit-identical** to non-tiled baseline (overlap saturates the tile coverage, blend math averages back to identity). Confirms blend correctness; not a stress test of tile boundaries.

### Key Files

- `components/modality_tiling.py` — `VideoModalityTiler` + `TiledLTXModel`.
- `model/transformer/modality.py` — `Modality` dataclass (isomorphic with upstream).
- `model/video_vae/tiling.py` — token-grid primitives (`split_by_count`, `identity_mapping_operation`, `TileCountConfig`).
- `tests/test_modality_tiling.py` — 8 unit tests bit-exact at 1e-6 (tile/blend round-trips, position normalization, cond overlap, wrapper baseline).

## HDR IC-LoRA Pipeline

Port of upstream v1.4 `ltx_pipelines.hdr_ic_lora.HDRICLoraPipeline`: a **single-stage ACEScct SDR-to-HDR** IC-LoRA on **LTX-2.5 packs only** (2.3 packs are refused at construction; there is no 2.3 HDR LoRA path any more). Subclasses `BasePipeline`; no Gemma, no audio, no upsampler, no prompt.

**Breaking (release notes):** `hdr-ic-lora` is now upstream's single-stage ACEScct SDR-to-HDR pipeline on LTX-2.5 packs; LogC3 / LTX-2.3 HDR and the `.hdr.npz` output are gone.

### Install and early refusals

The EXR writer needs the optional `hdr` extra: `pip install 'ltx-pipelines-mlx[hdr]'` (or `uv sync --extra hdr` in this repo); the HLG master needs an ffmpeg with the `libx265` encoder (Homebrew's has it). `HDRICLoraPipeline.__init__` checks, in order and **before the pack snapshot download**: OpenEXR importable + `libx265` listed by `ffmpeg -encoders` (`require_hdr_export_tools`), the `--text-embeddings` file loads, the LoRA resolves (a `.safetensors` path must exist locally, no HF call), and the pack is 2.5 (local dir checked in place; for a repo id only `embedded_config.json` is fetched). `generate` then refuses odd source width/height (4:2:0 master; upstream fails later in the encoder) and a short read (loaded frames != probed count; the count is decoded with `-count_frames` when the container has no `nb_frames`) before the DiT load.

### Flow

1. **Inputs**: `--hdr-lora` (`ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors` from the gated `Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR`; accept its licence once, then download it with `huggingface-cli download`) and `--text-embeddings` (the scene-emb `.safetensors` shipped in the same repo, key `video_context`). Both must be local files: anything else (e.g. a repo id) is refused before any download, with the exact `huggingface-cli download` command to run.
2. **Source**: MP4/MOV (`srgb_gamma` = display sRGB, EOTF applied; `srgb` = linear Rec.709) or an EXR-frame folder (`srgb` / `acescg` / `acescct`, `--frame-rate` mandatory). Converted to ACEScct by the input transform (`utils/hdr_media.py`). Frame count must be 8k+1; the output length matches the source.
3. **Conditioning order**: the VAE-encoded SDR clip at full resolution is the IC-LoRA reference (downscale 1, strength 1.0 by default). With seam keyframes on (default, `--keyframe-strength` 0.95) every DFR `resolve_canvas` x8 border gets a generated HDR slot plus a 1-frame SDR guide; `--no-keyframes` gives plain IC-LoRA.
4. **Denoise**: one stage, the 8-step distilled schedule, distilled transformer with the LoRA at fixed strength 1.0 (fused, or unfused on a pack below 8 bits; a `BlockLoraSource` under `--low-ram`). `--high-quality` duplicates each conditioning frame, generates 2N-1 frames and keeps every other one.
5. **Precision**: both VAE ends (image encoder, diffusion video decoder) run in **fp32**, the DiT in bf16 (upstream `vae_dtype = float32`); the denoised latent is cast to fp32 explicitly before the decode.
6. **Decode**: the keyframe-aware **diffusion** decoder streams chunks (`iter_frames`); the DiT is freed first.

### Outputs

- `<output>.mp4`: BT.2020 / HLG 10-bit HEVC master (always, whatever `--exr-colorspace`).
- `<stem>_<exr-colorspace>_exr/frame_*.exr`: EXR sidecar beside it (scene-linear ACEScg by default, `srgb_linear`, or `acescct` log codes).

### Status

Experimental (see docs/PIPELINE_MATURITY.md). Unit tests run without weights (`tests/test_hdr_ic_lora.py`, `tests/test_hdr_media.py`).

**Validated** on real weights (M2 Pro 32 GB, LTX-2.5 q8, `--low-ram`, seed 5, LoRA `ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0` + its scene-emb file, a sunlit-kitchen SDR clip at 768×512, 24 fps):

| run | wall-clock | denoise | decode (fp32 diffusion) | peak footprint |
|---|---:|---:|---:|---:|
| 49 frames, seam keyframes (default; 6912 tokens) | 1097 s | 8 × 83 s | 419 s | 13.4 GB |
| 49 frames, `--no-keyframes` (5376 tokens) | 761 s | | | |
| 25 frames, `--high-quality` (49 generated, 6144 tokens; 25 written) | 1013 s | | 412 s | 13.4 GB |

- HLG master: HEVC `yuv420p10le`, `bt2020` / `arib-std-b67` / `bt2020nc`, every frame. Its inverse-OETF luminance correlates 0.98 with the EXR frame (converted to Rec.2020).
- EXR (ACEScg): no NaN, min ≥ 0. Default run: max 13.0, 15 % of pixels above 1.0. The source's near-white areas (the window) average 3.25 against 0.42 elsewhere: real highlights. `--no-keyframes`: max 10.1, window 1.86. `--high-quality`: max 23.1, window 4.16.
- Same picture as the SDR source. The LoRA lifts mid-tones by ~1.3× against the source's sRGB-EOTF linear (median ratio 1.36 default, 1.25 without keyframes); with that gain compensated, clipped mid-tones sit at 22.9 dB / 25.1 dB PSNR.
- The official scene-emb file stores `video_context` as `(1024, 4096)` with no batch axis; `load_video_context` adds it.

### Key Files

- `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/hdr_ic_lora.py` — `HDRICLoraPipeline`, `dfr_seam_roles`, `load_video_context`.
- `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/utils/hdr_media.py` — input/EXR/HLG media IO (`VideoInput`, `EXRVideoInput`, `EXRColorSpace`, `encode_hdr_outputs`).
- `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/cli.py` — `hdr-ic-lora` parser, `_resolve_hdr_input` (upstream messages verbatim), `_cmd_hdr_ic_lora`.
