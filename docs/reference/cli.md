# ltx-2-mlx — CLI commands and examples

Every subcommand with worked examples. The flag-by-flag table for users is [docs/PIPELINES.md](../PIPELINES.md). Moved from the agent instructions; rules for agents and contributors stay in [AGENTS.md](../../AGENTS.md).

## CLI Commands

The user-facing pipelines guide (decision tree, per-pipeline cards, flag matrix) lives at [docs/PIPELINES.md](../PIPELINES.md); `tests/test_docs_flags.py` keeps its flag lists, and the `train` and `preprocess` lists of this page, in sync with `cli.py`. Quick reference:

Entry point: `uv run ltx-2-mlx <command>`. Available commands:

| Command | Pipeline | Tier | Description |
|---------|----------|------|-------------|
| `generate` | T2V / I2V (mode flag required) | Stable | `--one-stage` (dev+CFG @ target), `--two-stage` (dev+CFG+upscale, recommended), `--two-stages-hq` (res_2s+CFG+upscale), `--distilled` (distilled+upscale, fastest), `--dfr` (2.5 packs, experimental; distilled + detailing IC-LoRA). `--image` for I2V on any mode. `--segment` for Prompt Relay temporal prompt gating. `-f/--frames` defaults to auto-predicted duration on 2.5 packs (via `DurationHead`) and is **required** on 2.3 packs (immediate `ValueError` before any Gemma load if omitted). `--auto-duration MIN:MAX` overrides the predictor's clamp range on 2.5 packs. `--no-audio` skips audio decode + mux (mp4 with no audio track; video unchanged, audio latents still generated jointly). `--num-generated-keyframes N` (2.5 packs) adds N generated keyframe slots to stage 1 for fast motion. `--dfr` (2.5 packs) adds `--temporal-upscalings {0,1,2}` for post-hoc temporal x2 refine rounds (default 0) and `--spatial-upscalings {1,2}` for a full-res spatial detailing epilogue (default 1). |
| `ic-lora` | IC-LoRA | Stable | Two-stage generation with control video conditioning (depth, canny, pose, motion tracks) |
| `hdr-ic-lora` | HDR IC-LoRA | Experimental | Single-stage ACEScct SDR-to-HDR IC-LoRA (LTX-2.5 packs only): HLG BT.2020 10-bit mp4 + ACEScg EXR frames. Takes `--input`, `--hdr-lora`, `--text-embeddings` (no prompt) |
| `a2v` | Audio-to-video | Beta | Two-stage audio-conditioned generation (Euler + CFG). Sync quality depends on prompt-audio alignment. `--distilled` (Experimental): the distilled path, no CFG, input audio frozen in both stages; `--dfr` (Experimental, 2.5): the same on the DFR base path |
| `retake` | Retake | Beta | Regenerate a time segment of an existing video (dev model + CFG). `--distilled` (Experimental): the distilled model on the 8-step distilled table, no CFG (upstream's default retake mode) |
| `extend` | Extend | Beta | Add frames before or after an existing video (dev model + CFG). `--distilled` (Experimental): append on the distilled two-stage path, the source's last 25 frames pinned (upstream chunk continuation) |
| `lipdub` | LipDub | Experimental | Lip-dub a reference video → re-sync visuals to source audio. Output audio is a VAE+vocoder reconstruction (audible artifacts on rich music). Uses pre-1.0 LipDub IC-LoRA. Stage 2 uses stage 1's generated audio as its reference (upstream Dub-It); the stage-1 reference is the source audio sliced or zero-padded to the clip window (#174). |
| `enhance` | Prompt enhancement | Stable | Enhance a text prompt using Gemma (no video generation) |
| `info` | Model info | Stable | Lists the pack's safetensors files and a naive RAM estimate (total weights × 1.3; ignores `--low-ram` and which transformer a mode loads, so it overstates 2.5 packs) |
| `train` | Training | Stable | Train a LoRA or full model from YAML config (requires ltx-trainer-mlx) |
| `preprocess` | Data preprocessing | Stable | Encode raw videos into latents + conditions for training |
| `slice` | Training data | Stable | Slice long videos into normalized training clips (audio retained) |

`generate --one-stage/--two-stage/--two-stages-hq`, `a2v`, `retake` and `extend` use the dev model with CFG; `generate --distilled/--dfr`, `a2v --distilled`, `retake --distilled`, `extend --distilled`, `ic-lora` (unless `--dev-transformer`), `hdr-ic-lora` and `lipdub` use the distilled model without CFG. Common flags: `--model`, `--prompt`, `--output`, `--seed`, `--quiet` (`hdr-ic-lora` has its own set: no `--prompt`). CFG modes (`generate --one-stage/--two-stage/--two-stages-hq`, `a2v`, `retake`, `extend`) take `--negative-prompt TEXT` (default: upstream `DEFAULT_NEGATIVE_PROMPT`; `""` is encoded verbatim; always one global prompt, even with `--segment`); `generate --distilled` / `--dfr` reject it (no CFG) unless `--nag` applies it through Normalized Attention Guidance (see "Negative prompt without CFG" below), and the distilled-sampler IC-LoRA family (`ic-lora`, `hdr-ic-lora`, `lipdub`) does not expose it. Every denoising stage prints an `[estimate]` work line (steps × passes × tokens = forwards) on stderr before step 1 and a time projection after the first computed step, refined once after the second (`utils/estimate.py`; retake/extend note that cost follows total clip length). Tier semantics + promotion criteria live in [docs/PIPELINE_MATURITY.md](../PIPELINE_MATURITY.md).

### Low-RAM Example

```bash
# bf16 inference on a 32 GB Mac via block streaming
ltx-2-mlx generate --two-stage \
  --model dgrauet/ltx-2.3-mlx \
  --prompt "a fox in the forest" \
  --low-ram \
  -H 480 -W 704 -f 33 --frame-rate 24 -o fox.mp4

# q8 inference fits 16 GB Macs (2.3 packs require -f explicitly — no DurationHead)
ltx-2-mlx generate --distilled \
  --model dgrauet/ltx-2.3-mlx-q8 \
  --prompt "a fox in the forest" \
  --low-ram -f 97 --frame-rate 24 -o fox.mp4
```

`--low-ram` is supported on every `generate` mode (incl. `--distilled` and `--dfr`), `a2v`, `ic-lora`, `hdr-ic-lora`, `lipdub`, `retake` and `extend`. Bind-time LoRA fusion handles custom `--distilled-lora-strength`, ic-lora's control LoRAs and `generate --lora` (community LoRAs); on packs below 8 bits the last two are applied unfused instead (`LTX2_LORA_MODE`). See `## Block Streaming` below for details.

### IC-LoRA Example

```bash
# Union Control (depth, canny, pose)
ltx-2-mlx ic-lora \
  --prompt "a person walking" \
  --lora Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control 1.0 \
  --video-conditioning depth_map.mp4 1.0 \
  --frame-rate 24 -o output.mp4

# Motion Track Control
ltx-2-mlx ic-lora \
  --prompt "particles moving" \
  --lora Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control 1.0 \
  --video-conditioning tracks.mp4 1.0 \
  --frame-rate 24 -o output.mp4
```

Flags: `--lora PATH STRENGTH` (repeatable, supports HF repo IDs), `--video-conditioning PATH STRENGTH` (repeatable), `--conditioning-strength`, `--skip-stage-2`, `--image`.

**Dev mode** (`--dev-transformer FILE`, opt-in — default stays distilled): fuses the distilled LoRA (`--distilled-lora`, `--distilled-lora-strength` default 0.5) **alongside** the task IC-LoRA in the same pass and keeps both across stages (Comfy Union-Control recipe). Missing `--dev-transformer` hard-fails (no silent distilled fallback). `--single-stage`: full-res one-pass (no upsampler / Stage 2), takes precedence over `--skip-stage-2`.

**Cheap topologies** (0.14.17, community PR #68): `--upsample-only` = half-res gen (control applied throughout) → 2× latent upsample → decode directly, no refine — fast rough draft (~3× faster than `--single-stage`). Add `--refine-steps N` for a **control-aware refine** after the upsample: the control is re-encoded at full res and re-appended with the IC-LoRA **kept fused** (no clean-model reload), unlike the legacy Stage 2 which is control-blind. `N` maps onto the distilled sigma tail (`N=3` == `STAGE_2_SIGMAS` depth; capped at 8); each refine step is ~8× a Stage 1 step (full-res gen + appended control tokens, O(n²) attention). `--refine-steps` without `--upsample-only` is silently ignored. Both flags ignored under `--single-stage`/`--skip-stage-2`.

**`--stage-2-ic-lora`** (upstream `ltx_pipelines.ic_lora --stage-2-ic-lora`, `resolve_ic_lora_stages`): the default two-stage path, but stage 2 keeps the IC-LoRA (no clean-model reload) and appends the reference re-encoded at full resolution, same sigmas. Stage 2 noises in upstream's order (init → conditionings → mask-aware noise), not the legacy scalar blend. Ignored under `--single-stage`/`--skip-stage-2`/`--upsample-only`.

#### Static-scene I2V recipe (preserve identity)

The `generate` modes (`--one-stage`, `--two-stage`, `--two-stages-hq`, `--distilled`) don't preserve the input image's identity over 4 sec with descriptive prompts — even with multi-anchor I2V (`--image PATH 0 1.0 --image PATH 96 1.0`) or STG=1.0. The model uses the anchor as initialization but generates freely afterwards, drifting toward the prompt's distribution. Same behavior upstream.

The **upstream-iso pattern** for static-scene identity preservation is `ic-lora` with a control video replicated from the source image. Validated on Phoenix Q15 (1280×704×97 in 15 min on M2 Pro 32 GB, identity preserved throughout):

```bash
# 1. Generate canny control video by replicating the source image
ffmpeg -y -loop 1 -i input_image.jpg \
  -vf "scale=W:H:force_original_aspect_ratio=increase,crop=W:H,edgedetect=mode=canny:low=0.1:high=0.4,format=yuv420p" \
  -frames:v N -r 24 -c:v libx264 -preset veryfast -crf 18 \
  control_canny.mp4

# 2. ic-lora with Union Control + canny + I2V anchor
ltx-2-mlx ic-lora \
  -p "your cinematic prompt..." \
  --lora Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control 1.0 \
  --video-conditioning control_canny.mp4 1.0 \
  --image input_image.jpg \
  --low-ram -W W -H H -f N --frame-rate 24 --seed ... \
  -o output.mp4
```

Why it works: `VideoConditionByReferenceLatent` (used by ic-lora) adds conditioning tokens **frame-by-frame** rather than just at the anchor positions. The replicated canny edges give the model a stable spatial structure throughout the clip, and the Union Control LoRA is trained to respect that structure. Faster than `--two-stage` modes (~4× shorter wall-clock) because distilled defaults (8+3 steps, no CFG = 1 forward/step).

Alternatives via Union Control LoRA: depth maps (need external depth model like Depth-Anything-V2) or pose maps (OpenPose). Canny edges work for general scenes and require only ffmpeg.

### HDR IC-LoRA Example

```bash
# SDR mp4 -> HLG master + ACEScg EXR frames (LTX-2.5 pack required; LoRA repo is gated)
huggingface-cli download Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR --local-dir hdr-lora
ltx-2-mlx hdr-ic-lora \
  --model dgrauet/ltx-2.5-mlx-q8 \
  --input source_sdr.mp4 \
  --hdr-lora hdr-lora/ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors \
  --text-embeddings hdr-lora/ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors \
  --low-ram -o out.mp4

# EXR-frame input (needs --frame-rate), ACEScct EXR sidecar
ltx-2-mlx hdr-ic-lora --input frames_acescg/ --input-colorspace acescg --frame-rate 24 \
  --exr-colorspace acescct --hdr-lora ... --text-embeddings ... --low-ram -o out.mp4
```

Flags: `--input PATH` (MP4/MOV, or a directory of `*.exr` frames), `--output-path/-o`, `--hdr-lora PATH`, `--text-embeddings PATH` (all required), `--input-colorspace {srgb_gamma,srgb,acescg,acescct}` (default `srgb_gamma`; MP4/MOV take `srgb_gamma`/`srgb`, EXR folders take `srgb`/`acescg`/`acescct`), `--exr-colorspace {srgb_linear,acescg,acescct}` (default `acescg`), `--frame-rate` (EXR folders only, forbidden for MP4/MOV), `--seed`, `--high-quality` (2x frames internally, ~2x slower), `--no-keyframes`, `--keyframe-strength` (0.95), plus `--model` (default `dgrauet/ltx-2.5-mlx-q8`), `--low-ram`, `--quiet`. Output length matches the source (frame count must be 8k+1). Removed vs the old LogC3 command: `--prompt`, `-H/-W/-f`, `--lora`, `--video-conditioning`, `--image`, `--stage1-steps`, `--stage2-steps`, `--skip-stage-2`, `--conditioning-strength`, `--tile-*`.

### Two-Stage Example

```bash
# Two-stage with Euler sampler (auto-selects q8 model; -f required on 2.3 packs)
ltx-2-mlx generate \
  --prompt "a scene description" \
  --two-stage -f 97 --frame-rate 24 -o output.mp4

# HQ with res_2s second-order sampler (higher quality, ~2x slower)
ltx-2-mlx generate \
  --prompt "a scene description" \
  --two-stages-hq -f 97 --frame-rate 24 -o output.mp4

# With I2V conditioning
ltx-2-mlx generate \
  --prompt "animate this" \
  --two-stage --image photo.jpg -f 97 --frame-rate 24 -o output.mp4

# On a 2.5 pack, -f can be omitted — duration is auto-predicted from the prompt/image
# via the DurationHead (see "LTX-2.5" section below), or clamped with --auto-duration MIN:MAX
ltx-2-mlx generate \
  --model /path/to/ltx-2.5-mlx-q8 \
  --prompt "a scene description" \
  --distilled --auto-duration 2:6 --frame-rate 24 -o output.mp4
```

Flags: `--two-stage` (Euler), `--two-stages-hq` (res_2s), `--cfg-scale` (default 3.0), `--stg-scale` (default 1.0; 0.0 on `--two-stages-hq`), `--stage1-steps` (default 30 standard, 15 HQ), `--stage2-steps` (default 3; a shorter count takes the **last** N sigmas of the stage-2 table via `scheduler.shorten_schedule(..., keep="tail")`, so it always ends at σ=0 — a stage 1 on the fixed distilled table uses `keep="start"`: σ=1.0 then the last N sigmas), `--refine-audio` (`--two-stage` only: denoise the audio in stage 2 too, see below), `--image`, `-f/--frames` (required on 2.3 packs; optional on 2.5 packs — auto-predicted when omitted), `--auto-duration MIN:MAX` (2.5 packs only — overrides the predictor's clamp range; explicit `-f` wins over `--auto-duration` if both are given, with a warning).

### Prompt Relay (`--segment`)

Community port (WhatDreamsCost/Kijai) — sequence local prompts over time within one generation. A training-free additive Gaussian penalty on the text cross-attentions — video (`attn2`) and audio (`audio_attn2`), as the reference node patches both — gates each local prompt's token range to a slice of the timeline; the global `--prompt` still applies to every frame.

```bash
ltx-2-mlx generate --distilled --prompt "cinematic, a woman in a bedroom" \
  --segment "sitting on the bed" \
  --segment "standing and turning to the window" --frame-rate 24 -o out.mp4
```

Flags: `--segment "TEXT" [LEN_FRAMES]` (repeatable, timeline order; LEN in latent frames, omit to auto-distribute), `--relay-epsilon` (default 1e-3, smaller = sharper), `--relay-strength` (default 1.0, video penalty), `--relay-audio-strength` (default 1.0 on `--distilled` / `--dfr`, 0 on the CFG modes; audio penalty; `0` = video-only relay, exactly the pre-audio behaviour), `--relay-audio-epsilon` (default: `--relay-epsilon`). Works on all `generate` modes; on CFG modes the masks apply to the **positive passes only** (never the negative). **Not compatible with modality tiling** (raises). Correctness hinges on the Gemma connector front-packing valid tokens to column *i* (`_replace_padding_with_registers`) — token *i* in encode order → column *i* in the `Nk` axis. Inert on the default path (no `--segment` → both `video_cross_attention_mask` and `audio_cross_attention_mask` are `None`, byte-identical output). Key files: `conditioning/prompt_relay.py` (`build_relay_mask`, `build_relay_mask_audio`); `video_cross_attention_mask` / `audio_cross_attention_mask` kwargs threaded `LTXModel → BasicAVTransformerBlock → attn2` / `audio_attn2` by the four sampler loops; per-stage builders `BasePipeline._prompt_relay_mask_builder` / `_prompt_relay_audio_mask_builder`.

**On 2.5 packs.** The Gemma-4 text encoder tokenizes with the pack's HuggingFace `tokenizer.json`, which (unlike the
mlx-lm Gemma-3 tokenizer of the 2.3 packs) adds no `<bos>` and no `<eos>`; `map_token_ranges` measures with the same
`encode` the encoder runs, so its ranges are the encoder's columns either way. `tests/test_prompt_relay_ltx25.py`
(runs when the local pack is found, like the other `LTX25_Q8_DIR` tests) pins that chain on the real tokenizer: each
range decodes to exactly its local prompt (quoted speech, non-ASCII, repeated spaces), the ranges index the valid
tokens `Gemma4TextEncoder.tokenize` left-pads, and after `_replace_padding_with_registers` the mask's penalised
columns are exactly those tokens. It fails if the encoder starts prepending `<bos>` (upstream's `LTXGemmaTokenizer`
does on Gemma 4; this port's encoder does not), which would shift every range by one column.

Validated end to end on the 2.5 q8 pack (M4 Pro 48 GB, `--distilled` and `--dfr`, 512×768×97 = 13 latent frames,
seed 5, global "a woman in a kitchen, static camera" + `--segment` "she smiles at the camera" / "she turns around and
walks away toward the window"; the no-relay arm encodes the same combined text as one `--prompt`). A face detector
(insightface, score ≥ 0.6) gives the last frame where her face is visible:

| run | segment lengths (latent frames) | last frame with her face | stage-1 / stage-2 s/step | peak footprint |
|---|---|---:|---:|---:|
| `--distilled`, no relay | — | 46 | 7.23 / 29.25 | 25.7 GB |
| `--distilled` | 7 / 6 (auto) | 64 | 7.34 / 29.65 | 25.7 GB |
| `--distilled` | 3 / 10 | 36 | 7.36 / 29.15 | 25.7 GB |
| `--distilled` | 10 / 3 | 69 | 7.36 / 29.15 | 25.7 GB |
| `--dfr`, no relay | — | 65 | 8.87 / 46.75 | 39.0 GB |
| `--dfr` | 7 / 6 (auto) | 65 | 8.86 / 47.30 | 39.5 GB |
| `--dfr` | 3 / 10 | 47 | 8.84 / 47.00 | 39.2 GB |

The turn follows the segment lengths (36 → 64 → 69). It lands where the second segment's plateau starts, not on the
nominal boundary: with the default `--relay-epsilon` both local prompts are strongly penalised in the latent frames
between the two plateaus (half-width `L // 2 - 2`), so the global prompt alone drives that stretch. Without relay the
2.5 model already plays the two sentences in order (its native multishot) and turns at frame 46; on `--dfr` the auto
split turns at frame 65 with or without relay, and a 3 / 10 split moves the turn to frame 47. Overhead: one mask build per stage (≈3 ms, 10 MB at 4,992 stage-2
tokens), within the 1 s resolution of the step timer.

**Audio (`audio_attn2`).** The reference node patches `audio_attn2` with the same segments. Audio tokens (25 per
second) do not map to whole latent frames, so token *i* of `Na` sits at `i * F / Na` latent frames
(`build_relay_mask_audio`, the reference's `build_temporal_cost_scaled`): same midpoints and plateau half-widths as the
video mask, its own `--relay-audio-strength` (default 1.0 on the distilled paths, the reference's `audio_strength`,
independent of `--relay-strength`; 0 on the CFG modes, see below; `PromptRelayInput.audio_strength=None` lets the
pipeline pick, `_prompt_relay_audio_mask_builder(..., default_audio_strength=...)`) and `--relay-audio-epsilon` (default: inherit, as the reference's `audio_epsilon=0`). Inert on a
frozen audio stream (`--two-stage` stage 2 without `--refine-audio`, a2v): `_prompt_relay_audio_mask_builder` builds nothing for it and the
four loops drop the kwarg (`_audio_relay_mask`). `--relay-audio-strength 0` passes `None`, so a video-only relay is
byte-identical to the relay before this flag existed.

Validated on the 2.5 q8 pack (M4 Pro 48 GB, AC power, `--distilled` 512×768×97, seed 5, one run per arm): global
"a woman in a kitchen, close-miked dialogue", segments `She … says: "Good morning!"` / `She waves goodbye and says:
"See you tomorrow."`. Word timings from Whisper large-v3-turbo; segment boundary = first pixel frame (`8k - 7`) of the second
segment's first latent frame `k`:

| run | lengths | boundary | "Good morning" | "See you tomorrow" | SyncNet LSE-C / offset |
|---|---|---:|---:|---:|---:|
| no relay (combined prompt) | — | 2.04 s | 0.92–2.18 s | 2.66–3.52 s | 6.94 / 0 |
| video relay (`--relay-audio-strength 0`) | 7 / 6 | 2.04 s | 1.00–2.20 s | 2.66–3.48 s | 6.51 / −1 |
| video + audio relay | 7 / 6 | 2.04 s | 0.00–0.84 s | 2.24–3.22 s | 7.12 / −1 |
| video relay | 4 / 9 | 1.04 s | 1.04–2.18 s | 2.62–3.52 s | 6.72 / −2 |
| video + audio relay | 4 / 9 | 1.04 s | 0.00–0.76 s | 1.14–2.12 s | 6.07 / 0 |
| video relay | 9 / 4 | 2.71 s | 1.06–2.20 s | 2.70–3.54 s | 6.43 / 0 |
| video + audio relay | 9 / 4 | 2.71 s | 0.00–1.68 s | 2.44–3.46 s | 5.47 / −1 |

The video-only relay leaves the speech where the model puts it whatever the boundary (the first line runs ~0.15 s
past a 2.04 s boundary and lies entirely after a 1.04 s one); with the audio mask each line moves into its own segment and
lip sync stays in range. One overlap: with 9 / 4 "See" starts 0.27 s before the video boundary (the audio mapping
places latent frame 9 at 2.80 s, not 2.71 s, see the reference's mapping above). 8 s (512×768×193, 13 / 12 auto split,
boundary 4.04 s): "See you tomorrow" at 6.39–7.22 s without relay, 4.44–5.74 s with the audio relay.

**Off by default on the CFG modes.** On `--two-stage` (dev + CFG, audio CFG 7.0) the audio mask did not move the speech
into its segments (2.5 q8, 384×640×97, segments 6 / 7, boundary 2.04 s, Whisper word timings). Seed 11: the same words at
the same times with and without it ("Good morning" 0.00–1.08 s, "See you tomorrow" 1.54–2.64 s). Seed 5: without it
"Good morning" 1.12–2.14 s and "See you tomorrow" 2.86–3.78 s; with it the first line was lost and the second spoken
across the boundary, at audio strength 1.0 and 0.5 alike, with STG off, with the isolated-modality pass off, and with
audio CFG 1.0 (garbled) or rescale 0 (silent). One knob at a time, one run each; the cause was not isolated. The CFG
modes therefore default to a video-only relay (byte-identical to the relay before the audio mask); an explicit
`--relay-audio-strength` still applies there.

**Cost.** Each mask is built once per stage on the CPU (video 3 ms / 10 MB bf16 at 4,992 tokens, 10 ms / 37 MB at
17,856; audio 0.1 ms / 0.2 MB) and reused by every step, pass and block. Under `LTX2_COMPUTE_DTYPE=float16` it reaches
`mx.fast.scaled_dot_product_attention` as float16 (`Attention._cast_inputs` clips it to float16's range: no overflow,
the attention stays float16); on the default path the queries are float32 and the bf16 mask does not change the
output dtype (checked by wrapping the kernel in real runs). A mask keeps the fused kernel; it costs an `attn2` call
+22 % in float32 (17.0 → 20.7 ms at 4,992 tokens) and +3 % in float16 (12.7 → 13.1 ms); `audio_attn2` calls are
under 1 ms either way. Per step (M4 Pro, 512×768×97, steps 2+):

| run | stage 1 s/step | stage 2 s/step | peak footprint |
|---|---:|---:|---:|
| no relay / video relay / video + audio relay | 7.21 / 7.36 / 7.36 | 29.25 / 29.15 / 29.65 | 25.7 GB |
| `LTX2_COMPUTE_DTYPE=float16`: no relay / video + audio | 6.31 / 6.21 | 25.00 / 24.95 | 24.9 GB |
| `LTX2_SOL_TAU=1.0,1.25,1.5`: no relay / video + audio | 7.21 / 7.34 | 26.50 / 26.90 | 25.8 GB |
| `--low-ram`, video + audio | 7.49 | 29.15 | 22.4 GB |
| 512×768×193: no relay / video + audio | 13.71 / 13.84 | 63.60 / 63.90 | 27.1 / 27.2 GB |

The step timer has 1 s resolution over each stage, so differences under ~2 % are noise. Sol keeps running: 141
stage-2 `attn1` calls ran sparse with and without the relay (the relay masks only `attn2` / `audio_attn2`).

### Negative prompt without CFG: NAG (`--nag`)

Experimental. Normalized Attention Guidance ([paper code](https://github.com/ChenDarYen/Normalized-Attention-Guidance),
LTX-2 port: kijai's `LTX2_NAG` node in `ComfyUI-KJNodes/nodes/ltxv_nodes.py`) applies a negative prompt on the distilled
paths, which run at CFG 1 and have no unconditional pass to extrapolate from. Inside every text cross-attention
(`attn2`, and `audio_attn2` unless `--nag-video-only`) the queries attend to the positive and to the negative context;
the two outputs are combined per token before the per-head gate and `to_out`:

```
z~ = z+ * s - z- * (s - 1);  r = ||z~||_1 / ||z+||_1 (over all heads);  z^ = z~ * min(1, tau / r);  z = alpha * z^ + (1 - alpha) * z+
```

```bash
ltx-2-mlx generate --distilled --nag --negative-prompt "mouth opened very wide, exaggerated mouth movements" \
  -p "..." -H 768 -W 512 -f 97 --frame-rate 24 -o out.mp4
```

Flags: `--nag` (needs `--negative-prompt`; `--distilled` and `--dfr` only, refused on the CFG modes), `--nag-scale` (11.0,
`>= 1`, `1` = off), `--nag-alpha` (0.25), `--nag-tau` (2.5), `--nag-video-only`; the defaults are the node's. Without
`--nag`, `--negative-prompt` stays refused on the distilled paths (it is not silently given another mechanism), and both
`nag` kwargs stay `None`: renders are byte-identical. Python: `generate_two_stage(..., negative_prompt=..., nag=NAGConfig())`
on `DistilledPipeline` / `DFRPipeline`. Every pass of the run is guided: both stages, and on `--dfr` the temporal rounds
and the spatial epilogue.

How it runs: the negative prompt is encoded once per run (`BasePipeline._encode_nag`, right after the prompt, +5.5 s on
the 2.5 pack) and travels as one `NAGGuidance` (a `NamedTuple`, so it crosses the `--low-ram` compiled block) through
`Stage1Result.nag` → the Euler / ancestral loops → `LTXModel` → `BasicAVTransformerBlock` → `Attention`
(`nag_encoder_hidden_states`). The block gives the negative context the same per-step prompt AdaLN modulation as the
positive (`prompt_scale_shift_table`), then the attention projects its K/V (once per block per step; the modulation
depends on sigma, so it cannot be hoisted) and runs a second `scaled_dot_product_attention` with the same queries and
**no mask** (Prompt Relay gates the positive prompt only). The combine runs in float32 whatever the compute dtype and
returns the attention's dtype. The loops drop the audio negative for an absent or frozen audio stream. Sol
(`LTX2_SOL_TAU`) is untouched: it covers `attn1` (141 stage-2 calls ran sparse with and without NAG).

Differences from the node, deliberate: (1) the node hands its patched forward the raw connector output, so on 2.3 / 2.5
checkpoints (`cross_attention_adaln`) its negative skips the modulation the positive gets; here both are modulated (on
the mouth test below the node's variant reduced the mean opening less, 0.243 → 0.172 against 0.145, and its largest
opening, 0.457, exceeded the unguided render's); (2) float32 combine (an L1 sum over 4,096 features overflows float16);
(3) `scale == 1` is off (the paper's `nag_scale > 1` gate) where the node uses `0`; (4) no NAG with CFG (the node allows
both), the audio negative comes from the same prompt (the node takes an optional separate audio conditioning).

Validated on the 2.5 q8 pack (M4 Pro 48 GB, AC power, `--distilled` 768×512×97, one run per arm). Mouth opening = inner-lip
gap / distance between the eye centres (insightface 3D-68 landmarks, every frame), negative `"mouth opened very wide,
exaggerated mouth movements, screaming"`:

| prompt, seed | off: mean / max / frames > 0.30 | NAG: mean / max / frames > 0.30 | Whisper WER off / NAG | SyncNet LSE-C off / NAG |
|---|---|---|---|---|
| man laughing "No way, we actually did it!", 5 | 0.243 / 0.435 / 19.6 % | 0.145 / 0.352 / 3.1 % | 0 / 0 | 6.14 / 4.75 |
| same, 11 | 0.169 / 0.298 / 0 % | 0.099 / 0.260 / 0 % | 0 / 0 | 4.66 / 4.23 |
| vlogger "Hi everyone, welcome back…", 5 | 0.199 / 0.458 / 15.5 % | 0.185 / 0.433 / 12.4 % | — | — |
| same, 11 | 0.222 / 0.441 / 22.7 % | 0.136 / 0.320 / 3.1 % | — | — |

The opening shrinks on all four; the speech is unchanged and the lips still follow it, with a lower sync confidence (smaller
mouth movements). A hands prompt (counting on the fingers, negative `"extra fingers, missing fingers, fused fingers,
distorted hands"`) changed the gestures but not the motion-blurred, merged fingers: NAG does not fix hands here. No harm on
an ordinary clip (kitchen dialogue, negative `"blurry, distorted hands, extra fingers, deformed face"`, seed 5): WER 0 in
all three arms (off / NAG / NAG video-only), LSE-C 6.94 / 7.10 / 6.83, the same audio level (−27.7 / −26.7 / −27.8 dB);
the NAG render is a different sample (lighter, softer look; MUSIQ 73.3 / 65.1 / 67.8, DOVER 0.859 / 0.854 / 0.860; `--nag-scale 5`
scores the same MUSIQ, 65.0). On seed 11 the words were the same and the NAG render was louder (−27.1 → −20.7 dB).

Cost (steps 2+, the step timer has 1 s resolution):

| run | stage 1 s/step off → NAG | stage 2 s/step off → NAG | whole render | peak footprint |
|---|---:|---:|---:|---:|
| `--distilled` (float32 compute) | 7.36 → 8.36 (+14 %) | 29.20 → 31.25 (+7 %) | 175 → 194 s | 25.7 → 25.6 GB |
| `--nag-video-only` | → 8.10 | → 30.85 | 193 s | 25.8 GB |
| `LTX2_COMPUTE_DTYPE=float16` | 6.21 → 7.24 | 24.95 → 26.60 | 154 → 171 s | 24.9 → 25.4 GB |
| `LTX2_SOL_TAU=1.0,1.25,1.5` | 7.36 → 8.36 | 26.45 → 28.50 | 167 → 199 s | 25.8 → 25.8 GB |
| `--low-ram` | 7.41 → 8.46 | 29.20 → 30.80 | 171 → 192 s | 22.4 → 23.2 GB |
| with `--segment` (Prompt Relay; measured with the audio mask on as well) | 7.34 → 8.36 | 29.60 → 31.65 | 176 → 195 s | 25.7 → 25.6 GB |
| `--dfr` 768×512×49 | 5.09 → 6.10 | 23.95 → 26.05 | 149 → 160 s | 39.3 → 39.0 GB |

The extra work is a second K/V projection of the 1,024-token text context and a second attention per cross-attention call,
so its share falls as the video grows: one `attn2` call (micro-benchmark, random q8 weights) costs +17.7 ms at 1,248
video tokens (×1.57), +36 ms at 4,992 (×1.41), +99 ms at 17,856 (×1.35), i.e. +0.85 / +1.7 / +4.8 s per 48-block forward;
`audio_attn2` +3–4 ms. Float16 margin on real weights: the largest |value| entering or leaving the combine was 434, with
no non-finite output; the tau clip acted on 26–38 % of the tokens.

Key files: `guidance/nag.py` (`NAGConfig`, `NAGGuidance`, `normalized_attention_guidance`), `model/transformer/attention.py`
(`nag_encoder_hidden_states`), `transformer.py` (modulation), `utils/samplers.py` (`_nag_for_states`), `_base.py`
(`resolve_distilled_nag`, `_encode_nag`). Tests: `tests/test_nag.py`.

### Multi-Anchor I2V (`--image` repeatable)

All `generate` modes (`--one-stage`, `--two-stage`, `--two-stages-hq`, `--distilled`, `--dfr`) support multiple `--image` flags. Each anchor takes `PATH FRAME_IDX STRENGTH [BINDING] [CRF]` where `FRAME_IDX` is the **pixel frame index** (0-based; for a 97-frame video the last frame is 96). The binding (upstream v1.5.0 `ImageReplace` / `ImageGuide`, `utils/types.py`; `ImageConditioningInput(path, strength, binding, crf)` is a frozen dataclass built with `.at` / `.replace` / `.guide`):

- `replace` → `VideoConditionByLatentIndex`: hard-replaces the latent that starts at that pixel frame (strongly preserved). Only pixel frame 0 or `1 + 8k` starts a latent under the causal VAE; frame `1 + 8k` is latent `k + 1` (`replacement_latent_index`), any other frame is refused (`ImageReplace frame_idx must be 0 or 1 + 8 * k, got N`)
- `guide` → `VideoConditionByKeyframeIndex`: appends soft reference tokens at that temporal position, any frame (frame 0 included)
- `auto` (default, `ImageConditioningInput.at`): frame 0 replaces, every other index guides
- With one token after STRENGTH, `auto`/`replace`/`guide` is the binding and a number is the CRF; with two, the binding comes first. Before 0.18 the binding was implied by the index (0 → replace) and Python callers built `ImageConditioningInput(path, frame_idx, strength, crf)`; tuples passed to `ic-lora` / `lipdub` still go through `.at`
- Validated (M2 Pro 32 GB, 2.5 q8, `--distilled --low-ram --no-audio`, 512×768×49, seed 5, a start image at 0 and a second image): the `auto` binding is byte-identical (sha256) to main with the second image at 24. Against that second image, `replace` at 25 holds frames 25–32 at 25.9 / 25.7 / 24.1 dB (frames 25 / 28 / 32), where the `auto` guide at 24 peaks at 26.7 dB on its frame and falls to 20.5 dB by frame 32. A `guide` at frame 0 matches the start image at 37.3 dB against 40.1 dB for the default replace
- Optional last value `CRF`: the H.264 CRF the image is re-compressed at before encoding (`0` = none). Omitted, it resolves from the checkpoint like upstream (`ImageConditioner.resolve_crf`, reading `model_version` from the VAE encoder's safetensors metadata): **33** before LTX-2.4 (2.3 packs carry no version → 33), **18** from 2.4 on (2.5 packs). Applies to every pipeline that takes images; an explicit CRF always wins.
- Image preprocessing mirrors upstream `load_image_and_preprocess` (`utils/media_io.py`): EXIF orientation + embedded ICC profile → sRGB, odd dims cropped to even, the CRF round trip encoded as 4:2:0 (`yuv420p`, bilinear RGB↔YUV, slice threads, as PyAV does upstream), then a PyTorch-style bilinear resize on floats (no antialias, no uint8 re-quantization) and `x / 127.5 - 1`. Until #188's audit we encoded 4:4:4 and resized with PIL Lanczos on uint8 (2.3 q8 latent corr 0.918 vs upstream on a 1672×941 image; 0.9993 after). Control / reference videos (`ic-lora`, `lipdub`, the `ic-lora` attention-mask video) go through the same resize: `media_io.decode_video_by_frame` (native size, no autorotate, like PyAV) + `media_io.video_preprocess` (upstream names), so a control whose aspect differs from the render is center-cropped, not stretched (#194; ffmpeg's `scale` filter used to stretch it, bicubic, on uint8). Torch golden: `tests/parity_video_preprocess_reference.py`. Torch golden: `tests/parity_image_preprocess_reference.py`.
- `FRAME_IDX` can also be `last` (or `end`): a local marker (`ImageConditioningInput.last`, `from_end=True`) that `resolve_frame_indices` (`utils/args.py`) places on `num_frames - 1` once the pipeline knows the frame count, so an end anchor stays on the final frame when `--auto-duration` picks the length (a fixed `96` would not). Resolved in every pipeline that takes `--image`, before any conditioning is built. On `--dfr` it is resolved against the requested length before the clip is padded to whole keyframe segments (`resolve_stage1_frames`, `distilled.py`), so `last` lands on the final frame of the trimmed output. `last` with `replace` is refused: the last frame (`8k`) never starts a latent.
- A guide may sit outside the clip, as upstream since v1.6.2 (`assert_image_frames_in_clip` skips guides): a negative index is that many frames before frame 0 (`-1` for a look still just before the shot), an index `>= num_frames` is after the last frame. The index only sets the keyframe's time position (`VideoConditionByKeyframeIndex` offsets its coordinates by `frame_idx`). A `replace` must lie inside the clip: a negative one is refused when parsed, one at or past `num_frames` by `resolve_frame_indices`. **Until 0.18 a negative index counted back from the end (`-1` was the last frame); that local reading is gone, use `last`.** Not ported: upstream's `OutOfClipGuideRepeat` / `--out-of-clip-guides`, which only matters for chunked runs. Under `--dfr` an out-of-clip guide reaches stage 1 and stage 2; the temporal rounds and the spatial epilogue keep only the anchors inside each tile, as upstream's `rebase_image_conditionings`. `extend --distilled` refuses an index outside the new frames.

```bash
# Anchor both ends — model animates the transition
ltx-2-mlx generate \
  --prompt "woman stands up from chair and walks to kitchen sink" \
  --two-stage \
  --image sitting.jpg 0 1.0 \
  --image standing.jpg 96 1.0 \
  --image at_sink.jpg 136 1.0 \
  -f 137 --frame-rate 24 -o output.mp4

# Seamless loop — same image at start and end
ltx-2-mlx generate \
  --prompt "flowing water rippling" \
  --two-stage \
  --image frame.jpg 0 1.0 \
  --image frame.jpg 96 1.0 \
  -f 97 --frame-rate 24 -o loop.mp4

# End anchor with a predicted length (2.5 packs): `last` follows the frame count
ltx-2-mlx generate \
  --prompt "a door slowly swings shut" \
  --distilled \
  --image open.jpg 0 1.0 \
  --image closed.jpg last 1.0 \
  --auto-duration 2:6 --frame-rate 24 -o door.mp4
```

**Mode recommendations for multi-anchor:** `--two-stage` or `--two-stages-hq` (dev model + CFG) respects anchors most faithfully. `--distilled` (8 steps, no CFG) also honors them — soft keyframe anchors are hints, not law, so the model may drift from them at longer durations, but a distilled start+end smoke test (512×512×25) tracked both anchors cleanly, and so did a 768×512×97 comparison against the removed `keyframe` command on 2.5 (see [Interpolating between images](../PIPELINES.md#interpolating-between-images)). Interpolating between two images on the dev path is `--two-stage` with both images bound as guides and `--refine-audio` (see "Interpolating between images" below). `--one-stage` works but is slower than `--two-stage` at large resolutions.

**Frame count grid:** frame counts live on the 8k+1 grid; an off-grid request is floored to it with a warning before any latent is sized (`snap_num_frames`, #177; e.g. 87 → 81). `hdr-ic-lora` instead rejects an off-grid source. Valid counts: 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97, 105, 113, 121, 129, 137, …

### Audio-to-Video Example

```bash
# A2V with reference image
ltx-2-mlx a2v \
  --prompt "a singer performing" \
  --audio music.wav --image photo.jpg --frame-rate 24 -o output.mp4
```

Flags: `--audio` (required), `--audio-start` (default 0 s), `--frame-rate` (required, mirrors upstream `frame_rate=`), `--image` (optional I2V), `--cfg-scale` (default 3.0), `--stg-scale` (default 1.0), `--negative-prompt`, `--stage1-steps` (default 30), `--stage2-steps` (default 3), `--enable-teacache` / `--teacache-thresh` (LTX-2.3 packs), `--distilled` (experimental, see below), `--dfr` (experimental, 2.5 packs) with `--detailing-lora PATH_OR_REPO` (default: the official gated LoRA); `--distilled` with `--dfr`, and `--detailing-lora` without `--dfr`, are rejected.

```bash
# Distilled A2V: no dev model, no CFG (Lightricks' LTX-2.5_A2V_Two_Stage_Distilled workflow)
ltx-2-mlx a2v --distilled \
  --prompt "a woman talks to the camera" \
  --audio vocals.wav --image photo.jpg -H 1280 -W 704 -f 121 --frame-rate 24 -o output.mp4
```

`A2VidDistilledPipeline` (`a2vid_distilled.py`) is `DistilledPipeline` with two hooks swapped: `_stage1_audio_state` / `_stage2_audio_state` return the encoded input track as a frozen state (`create_noised_state(..., frozen=True)`, zero mask, per-modality sigma 0) instead of noise / the re-noised stage-1 audio, as upstream's `freeze_audio=True` does in both stages. Stage 2 re-attaches the source tokens rather than stage 1's output (identical anyway: a frozen stream comes out of both loops bit for bit). The default hook bodies are the old inline calls, so `generate --distilled` and `--dfr` are byte-identical. The audio encoding and the source-waveform mux are shared with `a2v` (`encode_source_audio` / `decode_with_source_audio` in `a2vid_two_stage.py`). Flags: the `a2v` ones minus `--cfg-scale`, `--stg-scale`, `--negative-prompt` and `--enable-teacache` (rejected up front); `--stage1-steps` defaults to 8. Validated (M1 Max, 2.5 q8, 7 Oct): `generate --distilled`, `--distilled --low-ram`, `--dfr` and `a2v` are byte-identical (sha256) to main at 512×768×49, seed 5; `a2v --distilled` takes 109 s against 631 s for `a2v` at that size (default environment), 87 s with `--low-ram` (fp16), ~400 s at 704×1280×121 and 942 s at 704×1280×241 with three image anchors (fp16).

`A2VidDFRPipeline` (`a2vid_dfr.py`, `a2v --dfr`, 2.5 packs) takes `A2VidDistilledPipeline`'s audio hooks and `generate_and_save` (behind a check that refuses a pack without keyframe slots before the audio encode) and `DFRPipeline`'s constructor and `generate_two_stage` (class order `A2VidDFRPipeline(A2VidDistilledPipeline, DFRPipeline)`): the keyframe canvas, the slots and the detailing stage 2 run as on `generate --dfr`, the input audio frozen in both stages. The canvas is padded to whole keyframe segments, so `_frozen_audio_state` right-pads the encoded track with zero tokens to the canvas (`fit_audio_tokens`); the padding is cut with the canvas padding. No temporal rounds or spatial epilogue; the decode is `decode_with_source_audio` (conv or plain diffusion decode, not the keyframe-aware one). Validated (M1 Max, 2.5 q8, float16, 16 Oct): 768×512×121 from a front-facing portrait, 248 s (peak 40.2 GB) against 186 s / 28.9 GB for `a2v --distilled`; SyncNet LSE-C 4.46 / 4.00, offset 0 both; ArcFace median 0.78 / 0.71; 768×512×113 (canvas 121): 242 s, LSE-C 4.69, ArcFace 0.80.

### Retake / Extend Example

```bash
# Retake: regenerate latent frames 2-5
ltx-2-mlx retake \
  --prompt "a different action" \
  --video source.mp4 --start 2 --end 5 -o retake.mp4

# Extend: add 4 latent frames after
ltx-2-mlx extend \
  --prompt "continue the scene" \
  --video source.mp4 --extend-frames 4 -o extended.mp4
```

Flags: `--steps` (default 30), `--cfg-scale` (default 3.0), `--stg-scale` (default 1.0), `--no-regen-audio` (retake only), `--distilled` (both; see below), `--image` (`extend --distilled` only).

Retake regenerates the audio tokens whose time interval overlaps the latent-frame window (`audio_window_tokens` in `retake.py`, as upstream's `TemporalRegionMask`). Before 0.17 the window was mapped to tokens proportionally and started late (token 15 instead of 10 for latent frames 2-5 of a 49-frame clip at 24 fps), so retakes that regenerate audio shift.

```bash
# Distilled retake: upstream RetakePipeline's default mode (distilled model, no CFG)
ltx-2-mlx retake --distilled \
  --prompt "a different action" \
  --video source.mp4 --start 2 --end 5 -o retake.mp4
```

`RetakePipeline(distilled=True)` encodes the prompt alone (`reject_negative_prompt` refuses a negative one), loads the distilled transformer the way `DistilledPipeline.load` resolves it (`transformer.safetensors`, else `transformer-distilled*.safetensors`, through `_load_transformer_with_optional_streaming`, so `--low-ram` and `LTX2_COMPUTE_DTYPE` apply) and runs `denoise_loop` on `shorten_schedule(DISTILLED_SIGMAS, steps, keep="start")`, like upstream's distilled retake (`DISTILLED_SIGMAS` + `SimpleDenoiser`, deterministic Euler; upstream does not switch retake to the ancestral sampler on 2.5 checkpoints, and an ancestral run of the same retake measured no difference). The window mask, the source noising and `--no-regen-audio` (audio frozen) are shared with the dev path, which is unchanged (`_guided_denoise` holds its guider setup). `RetakePipeline.extend` raises on a distilled pipeline; the distilled extend is `ExtendDistilledPipeline` (below). CLI: `--cfg-scale`, `--stg-scale` and `--negative-prompt` are rejected before anything loads; `--steps` defaults to the whole table (8). `LTX2_SOL_TAU` does not apply (one stage, no stage 2). Retake re-rolls the window; it follows a new action in the prompt only weakly (not a semantic editor). Validated (M1 Max, 2.5 q8, 7 Oct): at 512×768×49, seed 5, `retake --distilled` takes 148 s (14.4 s/step, Metal peak 23.4 GB) against 1793 s for `retake`, 120 s with `LTX2_COMPUTE_DTYPE=float16` (11.6 s/step), 148 s with `--low-ram` (22.4 GB footprint); 704×1280×121 float16: 695 s (76 s/step, 30.8 GB Metal peak while denoising), 716 s with `--low-ram` (9.5 GB while denoising). On an M4 Pro 48 GB the same 704×1280×121 float16 retake runs resident in 770 s.

```bash
# Distilled extend: continue a clip on the distilled two-stage path (upstream chunk continuation)
ltx-2-mlx extend --distilled \
  --prompt "what happens next" \
  --video source.mp4 --extend-frames 12 -o longer.mp4
```

`ExtendDistilledPipeline` (`extend_distilled.py`) mirrors upstream's chunk continuation (`ltx_pipelines.chunks`, used by `DistilledPipeline.stream_chunks`): a new window of `4 + extend_frames` latent frames starts with the previous window's last `next_video_carry_frames` (25 pixel frames = 4 latent frames) of video latent and the matching audio tokens (`round(25 / fps × 25)`) pinned at index 0, strength 1.0, in both stages (`VideoConditionByLatentIndex` / `AudioConditionByLatentIndex` there; here `VideoConditionByLatentIndex` over the patchified tokens for both). The previous window is the source clip, encoded at full resolution (the stage-2 carry and the output's first part) and at half resolution (the stage-1 carry; upstream's stage-1 carry is the previous stage-1 output, which a finished clip does not have). The rest is `DistilledPipeline`: `_stage1` (a new hook, `_stage1_video_conditionings`, appends the pinned tail; it returns nothing by default, so every other distilled path is unchanged), `_upsample_latent`, `_stage2` with the full-resolution tail as `extra_conditionings`, and the `_stage1_audio_state` / `_stage2_audio_state` hooks for the audio tail; sigmas, the ancestral sampler on 2.5, `--low-ram`, `LTX2_COMPUTE_DTYPE` and `LTX2_SOL_TAU` (stage 2) carry over. The window's first 4 latent frames are the source's last 4, so its other frames are appended to the source latent and the whole clip is decoded once (upstream decodes each chunk and crossfades the overlap; here the decoder sees one continuous latent). CLI: `extend --distilled`; `--direction before`, `--steps`, `--cfg-scale`, `--stg-scale` and `--negative-prompt` are rejected before anything loads. `--image PATH [FRAME STRENGTH [BINDING] [CRF]]` (repeatable; the dev `extend` rejects it) anchors the new frames, as upstream passes images to each chunk: FRAME counts the appended frames (`0` = first new frame, `last` = the last; an index outside the new frames, `-1` included, is refused), `resolve_frame_indices` resolves it against `8 × extend_frames`, then it is shifted by the 25 carried frames and handed to `_stage1` as `images`, so every anchor is a `VideoConditionByKeyframeIndex` guide (the window's latent grid starts on the carry: an explicit `replace` off frame 0 is refused, where upstream's chunks keep the binding on their own grid), re-encoded at full resolution in `_stage2`, its tokens cut before decoding (as on `generate --distilled`). Without `--image` `_stage1` gets `images=None` exactly as before. The source size must be on the two-stage grid (multiples of 64). Validated (M1 Max, 2.5 q8, 8 Oct): `extend` (dev + CFG), `generate --distilled`, `--dfr` and `retake --distilled` byte-identical (sha256) at 512×768×49, seed 5. `extend --distilled` at 512×768×49 + 2 latent frames: 103 s against 2398 s for `extend` (default environment). 704×1280×241 + 12 latent frames, float16: 589 s (source encode 79 s, Metal peak 32.6 GB; stage 1 145 s; stage 2 252 s, 80 s/step; decode 108 s); 693 s with `--low-ram` (same bytes, 31.7 GB footprint against 56.6 GB); stage-2 step 80 → 61 s with `LTX2_SOL_TAU=1.0,1.25,1.5`. `extend` on a 5 s cut of the same clip would denoise for ~5 h 50 min (176 s/forward × 120) against 502 s for the whole `extend --distilled` run. The frame change at the join is 6.3 against the clip's 95th percentile of 6.8 (5 s source: 3.1 against 5.8). The model sees only the 25 carried frames: on the 5 s source, whose last second shows her looking down, the face that comes up afterwards is a different-looking face (ArcFace to the reference 0.42 against 0.64 before). With that clip's frame 0 (front-facing) as an anchor at the last new frame, strength 0.7: new part 0.55 (0.65–0.78 from 1 s after the join on), Gemini "same woman" 7/10 instead of 2/10; on the 10 s clip 0.67 against 0.61, earrings and hair colour kept. No burn (saturation +4 %, contrast unchanged, brightness −5 % over the last half second); one frame change about twice its neighbours at the start of the last latent frame (8.7 and 8.3 against a p99 of 7.6 and 7.3). The anchored runs took 544 s and 612 s against 502 s and 589 s.

Source encode (`encode_video_tensor` / `encode_source_audio_latent` in `retake.py`: retake, extend and `extend --distilled`): the video and audio latents are evaluated while their encoder is loaded, before it is freed (`mx.synchronize` used to leave the VAE encode lazy, so it ran inside the first denoising step with the encoder, the source pixels and the DiT resident together). A source larger than one `TilingConfig.default()` tile (768/64 px, 80/24 frames) is encoded with `tiled_encode`, as upstream (`video_latent_from_file` → `tiled_encode(TileSizeConfig.default())`); a source that fits one tile keeps the untiled encode, the same computation. Sources larger than one tile therefore render differently from 0.16.2 (tile blending); sources within one tile are byte-identical. `VideoEncoder.tiled_encode` evaluates its accumulators after each tile instead of scheduling every tile in one graph at the end (same latents bit for bit; also used by `hdr-ic-lora`). Measured on an M1 Max 64 GB (2.5 q8): `retake` at 512×768×49 is byte-identical (sha256) to before, peak memory footprint 52.9 → 39.7 GB; the tiled encode of a 704×1280×121 source peaks at 31.2 GB Metal (38.5 GB without the per-tile evaluation; 704×1280×49: 31.4 GB untiled, 23.7 GB tiled).

### Training Example

To cut long videos into clips first, see [`slice`](../PIPELINES.md#slice) in the pipelines guide.

```bash
# 1. Preprocess videos into latents + conditions
ltx-2-mlx preprocess \
  --videos ./my_training_videos \
  --captions ./my_captions \
  --model dgrauet/ltx-2.3-mlx-q8 \
  -o ./preprocessed_data

# 2. Train LoRA from YAML config
ltx-2-mlx train --config packages/ltx-trainer/configs/lora_t2v.yaml
```

Flags for `preprocess`: `--videos` (required, searched recursively), `--output` (required), `--model`, `--height`, `--width` (resize, must be divisible by 32; give both, one alone is ignored), `--max-frames` (default 97), `--captions` (directory with .txt files matching video stems; default: the .txt file next to each video, else its file name), `--caption-ext` (default `.txt`), `--with-audio` (also encode audio latents for joint audio-video training), `--frame-rate` (override the fps probed per clip), `--gemma`.

Flags for `train`: `--config` (required, path to YAML config), `--low-ram` (gradient checkpointing; fits the dev model on 64 GB). See `packages/ltx-trainer/configs/` for examples.

**Programmatic hooks** (`LtxvTrainer(cfg).train(...)`, `ltx_trainer_mlx/trainer.py`):

- `step_callback: StepCallback` — `(step, total_steps, sampled_video_paths)` once per optimizer step, after validation/checkpointing. Arity is fixed at 3 (downstream apps pin it); exceptions propagate and abort the run.
- `metrics_callback: MetricsCallback` — `Callable[[StepMetrics], None]`, once per optimizer step right after the update + LR-scheduler tick (before validation/checkpointing). `StepMetrics` (frozen dataclass): `step` (1-based), `total_steps`, `loss` (mean of the step's gradient-accumulation micro-batch losses), `lr` (rate the optimizer applied for this update, read before `update`), `step_time_s` (first micro-batch forward to materialized update), `peak_memory_gb` (`mx.get_peak_memory()` in GiB: MLX high-water mark, not RSS; can exceed physical RAM). No extra GPU sync: the loop already materializes and `.item()`s every micro-batch loss. A raising `metrics_callback` is logged (warning + traceback) and disabled for the rest of the run; training continues. Tests: `tests/test_trainer_metrics_callback.py` (tiny real loop, no weights).

## Interpolating between images

There is no `keyframe` command or `KeyframeInterpolationPipeline`: upstream v1.5.0 removed the pipeline, and so does
this port. Its replacement (upstream's too) is `TI2VidTwoStagesPipeline` with every image bound as a guide
(`VideoConditionByKeyframeIndex`, both stages) and the audio refined in stage 2:

```bash
ltx-2-mlx generate --two-stage -p "..." --image a.png 0 1.0 guide --image b.png last 1.0 guide --refine-audio -f 97 --frame-rate 24 -o out.mp4
```

Python: `TI2VidTwoStagesPipeline.generate_and_save(..., images=[ImageConditioningInput.guide("a.png", 0, 1.0),
ImageConditioningInput.last("b.png", 1.0)], refine_audio=True)`. The old command defaulted to 20 stage-1 steps
where upstream used 30; the replacement runs the two-stage default, 30. On 2.5 packs, `generate --distilled` with a
start and an end `--image` is a faster alternative that tracked both images in a 768×512×97 comparison against the
old command (numbers in [docs/PIPELINES.md](../PIPELINES.md#interpolating-between-images)).

Old command against the replacement (M2 Pro 32 GB, 2.5 q8, 640×384×49, 30 stage-1 steps, `--stg-scale 0 --low-ram`,
seed 5, the same two unrelated images and prompt): 858 vs 840 s, peak footprint 23.2 vs 23.3 GB. Both match the
first image (34.4 / 33.9 dB) and the last (21.5 / 22.4 dB) and cross between the two scenes through a bright fade;
the replacement's crossing is smoother (largest frame-to-frame change 12.6 against 49.7) and its audio louder
(−25.4 vs −30.1 dB, the refined stage-2 track).
