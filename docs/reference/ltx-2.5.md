# ltx-2-mlx — LTX-2.5

What changes on LTX-2.5 packs: sampler, auto-duration, generated keyframes, DFR, decoders, limits. Moved from the agent instructions; rules for agents and contributors stay in [AGENTS.md](../../AGENTS.md).

## LTX-2.5

`generate --distilled --model <2.5-pack-dir>` runs end-to-end on a local
LTX-2.5 pack. No new CLI flag — generation is auto-detected from the pack's
`embedded_config.json` (`ff_bias is False` ⇔ 2.5) via
`is_ltx25_pack()`/`LTXModelConfig.from_checkpoint_dir()`, resolved once in
`TI2VidTwoStagesPipeline.__init__` (declared as `_is_25: bool = False` on
`BasePipeline`, inherited by `DistilledPipeline`) as `self._is_25`. The pack carries its own
Gemma-4 text encoder (`text_encoder.safetensors` + `text_encoder_config.json`,
selected by `select_text_encoder()`) — no `mlx-community` Gemma 3 download on
that path. 2.3 packs are byte-identical to before.

### Sampler

- Stage 1: `euler_ancestral_denoising_loop` (`EulerAncestralDiffusionStep(eta=ANCESTRAL_ETA, s_noise=ANCESTRAL_S_NOISE)`, 8 steps) on `LTX_2_5_DISTILLED_SIGMAS`.
- Stage 2: also `euler_ancestral_denoising_loop` (same eta / s_noise, `STAGE_2` renoise) on `LTX_2_5_STAGE_2_DISTILLED_SIGMAS`, as upstream since v1.4.0 (it used to keep stage 2 deterministic). This also covers DFR's stage 2, which reuses `_stage2`.
- Ancestral noise is seeded from `seed + ANCESTRAL_NOISE_SEED_OFFSET` (10000) for stage 1 and `seed + ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET` (20000) for stage 2, to decorrelate both from the initial-latent draw and from each other. 2.3 packs stay deterministic on both stages.
- Stage 2 upscaler resolves to `spatial_upscaler_x2_v1_0.safetensors` (vs `v1_1` on 2.3), falling back to the 2.3 stems; hard error only when none exists (#42 style).

### Auto-Duration (`DurationHead`, `-f` optional on 2.5)

2.5 packs ship a `duration_head.safetensors` (`packages/ltx-core-mlx/src/ltx_core_mlx/duration_head/`)
that predicts a clip length in seconds from the encoded prompt (+ image,
when present). `generate`'s `-f/--frames` default changed from a hardcoded
`97` to `AutoDuration()` (`DEFAULT_AUTO_DURATION`, clamp `[1.0, 20.0]`
seconds) across the five `generate` modes (`--one-stage`, `--distilled`,
`--two-stage`, `--two-stages-hq`, `--dfr`). `a2v` and `ic-lora`
keep `-f 97`. `retake`, `extend`, `lipdub` and `hdr-ic-lora` take their
length from the source video and have no `-f`.

- **On 2.5 packs**: omitting `-f` predicts the duration right after prompt
  encoding (`DurationPredictor.from_checkpoint(self.model_dir)`, built once
  in `BasePipeline.__init__`) and snaps it to the model's frame grid
  (`(num_frames - 1) % 8 == 0`). A `[auto-duration] predicted N frames
  (S.SSs @ FPS fps)` line prints to stderr when a prediction actually runs.
  `--auto-duration MIN:MAX` overrides the clamp range (seconds); explicit
  `-f` always wins over `--auto-duration` if both are given, with a stderr
  warning.
- **On 2.3 packs** (no `DurationHead` weights): omitting `-f` raises
  `ValueError: ... Pass num_frames explicitly.` **immediately** —
  `require_num_frames_source()` runs before any Gemma load or other work,
  so there's no wasted encode/download on the failure path. `-f` is
  effectively mandatory on 2.3.

```bash
# 2.5: let the DurationHead pick the length from the prompt
ltx-2-mlx generate --model /path/to/ltx-2.5-mlx-q8 --distilled \
  -p "a heavy wooden door creaks slowly open" -H 512 -W 512 --frame-rate 24 -o out.mp4

# 2.5: clamp the predicted duration to 2-4 seconds
ltx-2-mlx generate --model /path/to/ltx-2.5-mlx-q8 --distilled \
  -p "a heavy wooden door creaks slowly open" -H 512 -W 512 --frame-rate 24 \
  --auto-duration 2:4 -o out.mp4

# 2.3: -f is required — this fails fast with no Gemma/network activity
ltx-2-mlx generate --model dgrauet/ltx-2.3-mlx-q8 --distilled \
  -p "a heavy wooden door creaks slowly open" -H 512 -W 512 --frame-rate 24 -o out.mp4
# ValueError: num_frames was AutoDuration but this checkpoint has no DurationHead
# weights to auto-predict duration from (DurationHead ships from LTX 2.5 / gemma4
# onward). Pass num_frames explicitly.
```

Key files: `packages/ltx-core-mlx/src/ltx_core_mlx/duration_head/duration_head.py`
(`DurationHead`, `load_duration_head`); `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/utils/types.py`
(`AutoDuration`, `DEFAULT_AUTO_DURATION`); `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/utils/blocks.py`
(`DurationPredictor`, `require_num_frames_source`, `resolve_num_frames`,
`seconds_to_clamped_num_frames`); `_base.py::BasePipeline._require_num_frames_source`
/ `_resolve_num_frames`; `cli.py::_parse_auto_duration` / `_resolve_num_frames_arg`.

### Generated keyframe slots (`--num-generated-keyframes N`, 2.5 packs)

Port of upstream ``VideoGeneratedKeyframeSlots`` + the keyframe absolute-position
embedding. Extra single-pixel-frame token slots are appended to the stage-1
sequence at evenly spaced interior pixel frames (``linspace(0, F-1, N+2)``
rounded, endpoints excluded) with ``denoise_mask=1`` and a temporal RoPE span
of exactly one pixel frame; the model generates their content and conditions
the surrounding video on them, which relaxes the effective 8× temporal
compression where motion is fast. Cost: one latent frame of tokens per slot.
Stage 2 needs no slots (the effect is baked into the stage-1 latent). The
denoised slot content is extracted as ``(B, C, K, H, W)`` into
``BasePipeline.generated_keyframes`` before the conditioning tokens are cut; the
standard pipelines don't decode it (DFR does, with `--video-decoder diffusion`).

**Keyframe marker on every 2.5 render.** Upstream marks the target's *first
latent frame* in ``LatentState.keyframes_mask`` unconditionally (the causal
encoder makes it cover 1 pixel frame) and adds the learned
``keyframes_abs_pos_embedding`` to marked tokens right after ``patchify_proj``.
The 2.5 packs carry a small non-zero embedding (norm ≈ 0.05); before this port
we loaded it and never applied it, so 2.5 renders were slightly off upstream on
frame 0. Now applied on every 2.5 state (both stages, retake/extend included),
which shifts 2.5 outputs; 2.3 packs have no such parameter and stay
byte-identical. ``video_keyframes_mask`` kwarg on ``LTXModel.__call__``
(``None`` = exact no-op) is threaded from the state by all four sampler loops,
the TeaCache gate probe, ``Modality`` and the tiling wrapper.

**I2V frame-0 anchor was dropping the marker (fixed, DFR sub-project 4).**
``VideoConditionByLatentIndex.apply`` (the ``--image PATH 0 STRENGTH`` anchor)
rebuilt the latent state without carrying ``keyframes_mask`` /
``generated_keyframe_layout`` / ``generated_keyframes`` through, so the
first-frame keyframe marker above was silently dropped on every 2.5 I2V
render. It now carries the whole state through (``dataclasses.replace``, as
upstream's ``clone()`` + in-place write). 2.5 I2V outputs change (frame 0 now
gets the learned embedding, matching upstream); 2.3 packs are byte-identical.
``VideoConditionByReferenceLatent.apply`` and
``VideoConditionByKeyframeIndex.apply`` had the same hole for the
generated-keyframe-slot layout specifically — only visible on the DFR path,
where a reference conditioning follows the slots — and are fixed the same way.

Key files: ``conditioning/types/keyframe_slots.py`` (item + extraction),
``conditioning/mask_utils.py`` (``first_frame_keyframes_mask`` /
``extend_keyframes_mask``), ``model/transformer/model.py``
(``apply_keyframes_absolute_embedding``), ``utils/helpers.py``
(``evenly_spaced_keyframe_positions`` / ``generated_keyframe_conditionings``),
``BasePipeline._require_generated_keyframes_support`` (fails before any Gemma
load on packs without the embedding). Tests: ``tests/test_keyframe_slots.py``.

**Multishot prompting.** LTX-2.5's "native multishot" is a model capability, not
a pipeline feature: describe the shots in order in one prompt (see
[Lightricks' prompting guide](https://docs.ltx.video/open-source-model/usage-guides/prompting-guide)).
On this runtime, `--segment` (Prompt Relay) additionally gates local prompts to
time ranges when the model does not cut where you want.

### Two-Stage on LTX-2.5

`generate --two-stage --model <2.5-pack-dir>` runs the dev model + CFG
two-stage pipeline (half-res Stage 1 → upsample → distilled Stage 2 refine)
end-to-end on a local LTX-2.5 pack, same `is_ltx25_pack()` auto-detection as
the distilled path. T2V and I2V (`--image`) both work. `--two-stages-hq`
also runs on 2.5 packs (validated end to end; since #175 its stage 2 also runs res_2s).

```bash
ltx-2-mlx generate --model /path/to/ltx-2.5-mlx-q8 --two-stage --low-ram \
  -p "a heavy wooden door creaks slowly open" -H 512 -W 512 -f 49 \
  --frame-rate 24 -o out.mp4
```

### DFR base path (`generate --dfr`, 2.5 packs, experimental)

Port of upstream `DFRPipeline` (spatial_upscalings 1/2, temporal_upscalings 0/1/2 — complete). Runs on top of `DistilledPipeline`'s
`_stage1` / `_upsample_latent` / `_stage2` split.

**Canvas layout** (`dfr_layout.py`). The requested clip is padded to a whole number of keyframe
segments before stage 1 runs: candidate segment lengths are 24 and 32 pixel frames
(`SEGMENT_CANDIDATES`), and `choose_segment_length` picks whichever needs the least padding,
the larger candidate on a tie. One generated keyframe slot is placed at every segment boundary
(`[segment, 2*segment, ...]`) up to the padded length. The output is trimmed back to the requested
duration after stage 2 — the padding never reaches the saved file, only its keyframe slots do
(e.g. a 137-frame request pads to a 145-frame / 6-slot canvas and still writes 137 frames).

**Two stages.** Both stages, and the temporal rounds below, condition the transformer (RoPE
video positions, re-encoded I2V anchors, and the stage-2 slot/reference conditionings) at the
snapped `conditioning_fps(frame_rate)` (upstream `_conditioning_fps`: above 30 fps snaps to 60),
while audio token count/positions and the actual playback fps stay at the real `frame_rate`.
Matches upstream, which threads `fps=_conditioning_fps(frame_rate)` / `audio_fps=frame_rate`
through both `self.stage(...)` calls. At `frame_rate <= 30` (the default 24) `conditioning_fps`
is the identity, so nothing changes numerically; `--distilled` (outside DFR) is untouched.
- **Stage 1** (`_stage1`, half resolution, distilled/ancestral on 2.5): runs on the padded canvas
  with the keyframe slots injected via the same `--num-generated-keyframes` mechanism
  ([Generated keyframe slots](#generated-keyframe-slots---num-generated-keyframes-n-25-packs)),
  driven internally rather than by the CLI flag (`--num-generated-keyframes` is refused on
  `--dfr`). Optional I2V anchors (`--image`) apply as usual.
- **Stage 2** (`_stage2`, full resolution, ancestral on 2.5 like `--distilled`): the stage-1 video latent and its
  extracted keyframe-slot latents are each upsampled once (2× spatial, matching upstream's
  single-call-per-tensor shape), then denoised with two extra conditionings appended:
  `VideoGeneratedKeyframeSlots` (the upsampled slots, at the same canvas pixel-frame positions)
  and an IC-LoRA reference built from the pre-upsample stage-1 latent
  (`iclora_utils.reference_conditioning_from_latent`, strength 1.0, downscale factor read from
  the detailing LoRA's own metadata).

**Detailing LoRA attach.** The LoRA repo is gated on HuggingFace: `_resolve_detailing_lora` runs
before any model load and turns `GatedRepoError` into a `PermissionError` naming the licence page
(accept it once with the logged-in account). `_attach_detailing_lora` then resolves (downloads on first use) and attaches
`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler` at a fixed strength of 0.5
(`DETAILING_LORA_STRENGTH`, not a user knob) to the resident distilled transformer right before
stage 2, mirroring `ICLoraPipeline._fuse_loras`. On a pack below 8 bits (or with
`LTX2_LORA_MODE=unfused`) it is attached as run-time adapters, which the temporal rounds detach in
place. Otherwise it is fused: per block bind under `--low-ram` (a `BlockLoraSource`), else in place with
a re-quantization, since stage 1 is finished
and the transformer is never reused clean afterward.

**Audio.** A stage-2 audio state is created and denoised jointly with the video (as upstream), but
its result is discarded; the shipped audio is stage 1's (unpatchified and trimmed to the
requested duration in audio tokens), matching upstream. Under `--low-ram`, stage 2's per-forward
time also includes, when the LoRA is fused, the per-bind detailing LoRA fusion (dequantize -> fuse -> requantize on every
block bind of every step).

**Keyframe-aware decode.** `_decode_and_save_video` (overridden on `DFRPipeline`) builds a
`DecodeKeyframes` from the stage-2 slot latents (`BasePipeline.generated_keyframes`) and their
canvas pixel-frame positions (`decode_keyframes_from_slots`, `dfr.py`), dropping any slot whose
position falls outside the trimmed clip (the canvas padding). With `--video-decoder diffusion`
the slots are decoded as a second stream — joint neighborhood attention with the video stream, 2
nearest planes per video frame (and vice versa), plane noise seeded from the tile key's split —
where every joint window is upstream `joint_eager`'s **centered window clipped to the volume**
(`[i - k//2, i - k//2 + k) ∩ [0, L)`, fewer keys at a border), not natten's shift-inward window of
the plain path (`na3d`, untouched) —
and a tiled decode selects each tile's planes (inside the tile plus one neighbour on each side).
The conv decoder ignores the slots with a warning. Keyframe-aware renders are not
pixel-comparable to a plain render at the same seed (the extra stream changes every activation).

**Temporal rounds (`--temporal-upscalings {1,2}`).** Each round temporally x2-upsamples the
stage-2 video latent with the temporal latent upsampler (pack `temporal_upscaler_x2_v1_0.safetensors`,
resolved by `_resolve_temporal_upsampler_path` — a local `--temporal-upsampler-path` override skips
that lookup), then cuts the doubled timeline into `2**round` keyframe-seam tiles (`TemporalTilePlan`,
`dfr_layout.py`) at the carried keyframe positions (`seams = [2 * p for p in carry_positions]`) —
tiling is a hard split with **no overlap** (kept runs are disjoint), not a blend. A non-first tile
**starts on a keyframe plane with a pinned prefix** (upstream v1.4.0 `TilePrefix` / `tile_prefix` /
`lead_in_carryover`, ours in `dfr_layout.py` / `dfr.py::lead_in_latent`): cell 0 is the plane at the
last plane position before its seam (usually the previous tile's fresh mid-segment slot), cells
`1 .. (seam - plane) / 8` are the previous tile's finished output up to the seam, pinned by a
strength-1 `VideoConditionByLatentIndex` at index 0 (mask 0, so they *are* that output at every
step), and only the cells after the seam are kept. A tile is denoised as its own clip, whose cell 0
the model reads as one pixel frame: starting on a plane keeps content, shape and RoPE time in
agreement (the old mid-canvas lead-in ran 7 frames ahead). Each tile is re-denoised independently with the **distilled transformer, detailing
LoRA detached** (`_detach_detailing_lora`, run once before round 1: under `--low-ram` this drops the
`BlockLoraSource` from the streamer, otherwise it reloads a clean transformer) on the last 4 denoising
steps of the distilled sigma schedule (`TEMPORAL_SIGMAS = LTX_2_5_DISTILLED_SIGMAS[4:]`, 5 sigma
entries bracketing 4 steps) via ancestral Euler
(`EulerAncestralDiffusionStep(eta=TEMPORAL_ANCESTRAL_ETA=0.5)`, noise seed `seed + 1000*round + tile`).
Conditioning per tile: the carried keyframes after the tile's resume point (seam + 1) anchor it at
`ANCHOR_KEYFRAME_STRENGTH = 0.95` (soft, not a hard replace; anchors inside the pinned prefix are
dropped), plus fresh generated-keyframe slots at the *canvas* segment midpoints that fall in the tile,
and user images rebased on the tile window (prefix included; the binding is kept, as upstream v1.5.0 `map_frame_index`, so a guide on the tile's first frame stays a guide; a `replace` off frame 0 is refused before any model work, since the doubled timeline moves it off the latent grid, where upstream raises after stage 2). Audio is **frozen**, not re-denoised: stage 1's audio latent is windowed to the tile's
time range and resampled to the tile's new token count (`resample_audio_time`,
`audio_latent_for_tile`) as a `frozen` state (all-zero `denoise_mask`, sigma 0 for the audio prompt
AdaLN and the A→V gate — see "Frozen streams and per-modality sigma"), as upstream. The
transformer's conditioning fps is snapped by
`conditioning_fps()` — RoPE fps above 30 snaps to 60 (`_MAX_CONDITIONING_FPS = 60.0`); the actual
playback fps (`frame_rate * 2**temporal_upscalings`) is unchanged. After each round,
the carry bag (`generated_keyframes` / `generated_keyframe_positions`) is every plane on that round's
grid: the scaled anchors plus each tile's new slots, added as the tile finishes (existing planes win); the last round's bag
is what the keyframe-aware decode (`--video-decoder diffusion`) consumes instead of the stage-2 slots
— the conv decoder ignores it exactly as it ignores the stage-2 slots. Output frame count is
`(requested - 1) * 2**T + 1` at `frame_rate * 2**T` fps. Rounds refuse `--segment` (Prompt Relay) and
`--tile-frames` / `--tile-spatial` (modality tiling) up front, before any Gemma load.

**Temporal rounds validated** (M2 Pro 32 GB, LTX-2.5 q8, `--low-ram --no-audio`, seed 5, 512×768, `-f 121`,
pinned-prefix / no-overlap plan with global slots, #179): `--temporal-upscalings 1`: 241 frames at 48 fps in
1599 s; frames 0–79 are bit-identical to the pre-#179 render (the first tile is unchanged); the seam at
144→145 has a frame-to-frame change of 5.48 against the clip's 99th percentile of 6.09.
`--temporal-upscalings 2`: 481 frames at 96 fps in 4028 s; seam changes 3.31 / 3.08 / 3.42 against a 99th
percentile of 3.92. One isolated stall-then-jump at a latent border inside a round-2 tile (around frame 249
of the 96 fps render) comes from the model's temporal upsampler itself: it is already there when round 2
skips denoising (upsample only), and our temporal `LatentUpsampler` matches upstream torch to 1.6e-5 on the
pack weights — model-authentic, not a port bug; the round-2 tile denoise neither creates nor removes it.
Measured before #179/#180 (old overlapping lead-in tiles): `--dfr` without rounds byte-identical (sha256) to
`main`; T=1 round 1 = 2 tiles in 1073 s (~135 s per ancestral step on a 145-frame tile), max RSS 11.8 GB; T=2
round 2 = 4 tiles in 2393 s, max RSS 11.1 GB; round 1 with `--video-decoder diffusion`: the 10-plane carry
bag reaches the decoder (auto-tiled 3×1×3), 3382 s, 13.8 GB peak Metal. The first diffusion-decoder and
T=2 attempts were killed by the macOS GPU watchdog (display active) and passed with
`AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1`.

**Spatial epilogue (`--spatial-upscalings 2`).** With `spatial_upscalings=2` (the CLI's
`--spatial-upscalings {1,2}`, default 1) the dims are floored to multiples of 128 px (a stderr
warning when this changes the requested size), stage 1 runs at H/4 and stage 2 plus every temporal
round run at H/2 instead of the default H/2 / full res split — one extra spatial halving deferred
to a final epilogue. After stage 2 (and any temporal rounds) finish, `_run_spatial_epilogue`
details the H/2 latent up to full resolution (upstream v1.4.0 `run_spatial_epilogue`, tiled as v1.5.0): the carry
keyframe bag is decoded one plane at a time with the render's own decoder (conv or diffusion, seeded
`seed + 4000 + i`), Lanczos-upsampled ×2 in RGB, and re-encoded as strength-1.0 keyframe
conditionings at full resolution. When no user image sits at frame 0 of the final grid, the H/2
latent's first frame is decoded the same way (next seed) as an **opening plane** that anchors frame
0 of the first window and is not shipped. The H/2 video latent is spatially upsampled once more and
re-denoised **window by window** (`plan_epilogue_windows`): one window per last-round temporal tile
(the whole canvas without rounds), run sequentially, each non-first window starting on the last carry
plane before its seam with its lead-in pinned to the previous window's finished output, exactly as in
the temporal rounds. Per window: the carry planes after its resume point, the opening plane (first
window), user images on the final grid, an IC-LoRA reference built from the pre-upsample H/2 latent
cropped to the window, and stage 1's audio windowed and frozen. Each window runs the stage-2 sigma
table with the distilled transformer + detailing LoRA (0.5) in two phases (`epilogue_sigma_phases`):
one ancestral step, then the same conditionings re-applied to that output (no new noise) and the
remaining steps, both on **one spatial grid** (upstream v1.5.0): per axis the fewest tiles of at most
32 latent cells (`EPILOGUE_TILE_CELLS`, 1024 px) that overlap by 2 cells (`epilogue_tile_count`,
e.g. 2 × 1 tiles at 1536×1024, one tile up to 1024×1024; until v1.5.0 it was 2×2 then 4×4 with a
10-cell overlap, so `--spatial-upscalings 2` renders change); spatial tiles blend after every step through
`X0Model(TiledLTXModel(..., normalize_positions=True))`, windows are never blended. Seeds: initial
noise `seed + 2000 + 100 * window`, ancestral `seed + 30000 + pass` (window i: coarse 2i, fine
2i + 1). Upstream's own T=0 path builds `TemporalTilePlan([])`, whose seam split refuses an empty
boundary list; we treat it as one window. The re-encoded keyframes (not the
pre-epilogue slots) become the decoder keyframes for the final keyframe-aware decode. `--dfr
--spatial-upscalings 2` refuses `--tile-frames` / `--tile-spatial` (modality tiling collides with
the epilogue's own tiling) and `--segment` (Prompt Relay), both up front in the CLI before any
Gemma load, mirroring the temporal-rounds refusals above.

**Spatial epilogue on the v1.5.0 grid** (M2 Pro 32 GB, LTX-2.5 q8, `--dfr --spatial-upscalings 2 --low-ram
--no-audio`, seed 5, 1536×1024×49, against main's 2×2 then 4×4 grid on the same command): 2 × 1 tiles in both
phases, epilogue 1915 → 800 s, whole render 2243 → 1128 s, peak memory footprint 22.3 → 22.4 GB, peak Metal
during the decode 11.2 GB both; no seam in the 2-cell overlap band, mean |Laplacian| 12.21 → 12.07, PSNR 31.1 dB
between the two renders (a different sample: the ancestral passes see other tiles).

**Spatial epilogue validated** before the v1.5.0 grid (M2 Pro 32 GB, LTX-2.5 q8, `--dfr --low-ram --no-audio`, seed 5, `-f 49`;
per-window pinned passes, 2×2 coarse then 4×4, overlap 10, ancestral, #180): `--spatial-upscalings 2` at
1536×1024: 2272 s total, epilogue 1941 s, peak Metal 11.2 GB; with `--temporal-upscalings 1` (97 frames @
48 fps): 5015 s total, epilogue 4251 s, peak Metal 16.8 GB. No visible tile seam; the temporal seam's
frame-to-frame change is 1.20 against the clip's 99th percentile of 1.50. Measured before #179/#180 (single
2×2 window, overlap 12): `--spatial-upscalings 1` byte-identical (sha256) to main; max RSS 12.6 GB at
`--spatial-upscalings 2`; mean |Laplacian| 1.268 vs 1.202 for a direct `--spatial-upscalings 1` render at
1536×1024 (1190 s).

**Keyframe decode validated** (M2 Pro 32 GB, LTX-2.5 q8, `--low-ram --no-audio`, seed 5, 512×768×49,
baselines at the pre-keyframe base): `--dfr` (conv) and `--distilled --video-decoder diffusion` are
byte-identical (sha256) to the baselines; `--dfr --video-decoder diffusion` now decodes 2 planes
(`keyframes=2@[24, 48]`) in a 157.4 s decode phase vs 99.7 s plain (+58 %), peak Metal 10.73 vs
10.58 GB, PSNR 47.0 dB vs the plain decode (smooth per frame, no seam or flicker at the slot frames,
no visible sharpness change on this fog scene); forced 1×3×4 tiles: 470.7 s, 3.74 GB, 49.8 dB vs
untiled; `-f 137`: the slot at 144 is dropped, 5 planes, auto-tiled 2×1×2, 137 frames written. Torch
parity (upstream a95ab85): every plain and keyframe boundary ≤ 5.3e-6.

**Validated** (PR #150 e2e, M2 Pro 32 GB, LTX-2.5 q8, `--low-ram --no-audio`, seed 5):
`--distilled` at 512×768×49 is byte-identical (sha256) to `main` at 194 s, confirming the
`_stage1`/`_stage2` split is additive. `--dfr` at 512×768×49: 276.9 s total (stage 1: 8 steps at
10.7 s/forward over 864 video tokens; stage 2: 3 steps at 53.5 s/forward over 4128 tokens — target
+ 2 slots + the half-res reference), peak Metal 14.0 GB, max RSS 10.8 GB; frame 24 visibly sharper
(tree crowns, haze texture) than the plain distilled render at the same seed. `--dfr --image`
(I2V, frame-0 anchor) at the same shape: 283.8 s, first frame matches the source image. `--dfr -f
137`: canvas pads to 145 frames / 6 slots, 782.6 s, output trimmed back to 137 frames. `--dfr` at
768×1152×25 with `--video-decoder diffusion`: 464.5 s, decoded untiled, peak Metal 22.2 GB when first
measured — that was the decode promoted to fp32 by the fp32 stage-2 latent the sampler produces on
conditioned states (per-token sigma path); the diffusion decoder now casts its input to its weights'
dtype on entry (like the conv decoder) and the same decode peaks at ~12 GB (5.8 GB at 512×768×25).

**Key files:** `dfr_layout.py` (canvas), `dfr.py` (`DFRPipeline`), `distilled.py` (`_stage1` /
`_upsample_latent` / `_stage2`), `iclora_utils.py` (`reference_conditioning_from_latent`),
`tests/test_dfr*.py`.

### v1 limits (2.5 packs)

| Feature | Status |
|---|---|
| `--two-stage` (dev model + CFG) | supported (see above) |
| `--two-stages-hq` (res_2s + CFG) | supported — validated e2e on 2.5 (deterministic, audio at healthy 2.3-level loudness) |
| `DurationHead` / auto-duration (`-f` optional) | supported — `-f` defaults to `AutoDuration()` on `--one-stage`/`--distilled`/`--two-stage`/`--two-stages-hq`/`--dfr`; `--auto-duration MIN:MAX` overrides the clamp. Absent on 2.3 packs, where omitting `-f` now raises immediately (see "Auto-Duration" above) |
| `a2v` | supported — validated e2e on 2.5 (deterministic, conditioned audio faithfully reconstructed at -36.2 dB). `a2v --distilled` (Experimental): validated e2e on 2.5 q8 at 512×768×49 (± `--low-ram`) and 704×1280×121/241; `a2v --dfr` (Experimental): validated e2e on 2.5 q8 at 768×512×121 and 768×512×113 |
| `retake`, `extend` | supported — validated e2e on 2.5 (retake deterministic ×2; extend +N latent frames). `--low-ram` wired (mirrors upstream `offload_mode`): 49-frame retake that OOM'd now peaks at 13.8 GB. `retake --distilled` (Experimental): validated e2e on 2.5 q8 at 512×768×49 and 704×1280×121; `extend --distilled` (Experimental): validated e2e on 2.5 q8 at 704×1280, 10 s + 4 s (see Retake / Extend Example) |
| `ic-lora` | runs with the IC-LoRAs Lightricks has published for 2.5 (`Lightricks/LTX-2.5-22b-IC-LoRA-*`); run end to end with Refine-Details at 768×512×49 (M1 Max, q8, float16: 140 s fused, 127 s with `LTX2_LORA_MODE=unfused`) and with Colorization at 1024×576×49 on q4, where IC-LoRAs are applied unfused by default (M2 Pro: 802 s, against 761 s fused, which left the clip gray; [LoRA mode](metal-and-runtime.md#lora-mode-ltx2_lora_mode)). `--stage-2-ic-lora` keeps the IC-LoRA in stage 2 as upstream; longer multi-stage plans (`ICLoraPipeline(stages=...)`, tiled stages) are not ported |
| `lipdub` | not yet on 2.5 (no 2.5 Dub-It LoRA published) |
| `hdr-ic-lora` | supported, **2.5 only** (upstream v1.4 SDR-to-HDR IC-LoRA, ACEScct); Experimental, validated end to end on real weights (see "HDR IC-LoRA Pipeline" › Status) |
| `enhance` / `--enhance-prompt` | raises `NotImplementedError` (`_guard_enhance_not_gemma4`) — Gemma 3 only |
| `--enable-teacache` | raises `ValueError` — 2.3 polynomial isn't calibrated for 2.5 |
| Prompt Relay | supported — validated e2e on 2.5 `--distilled` and the `--dfr` base path (see "Prompt Relay"); token ranges pinned against the pack's Gemma-4 tokenizer; audio relay (`audio_attn2`) validated on 2.5 `--distilled` |
| Modality tiling | validated on 2.5 `--distilled` (see "Position layout divergence" under Modality Tiling) |
| NAG (`--nag`, negative prompt on `--distilled` / `--dfr`) | experimental — validated e2e on 2.5 `--distilled` and `--dfr` (see "Negative prompt without CFG: NAG") |
| Generated keyframe slots (`--num-generated-keyframes N`) | supported on `generate` (the four non-DFR modes, stage 1 only; `--dfr` places its own); refused up front on 2.3 packs (no `use_keyframes_abs_pos_embedding`) |
| DFR (`DFRPipeline`) | complete — shipped as `generate --dfr`: base path (spatial detailing with the official 2.5 detailing IC-LoRA), keyframe-aware decode on `--video-decoder diffusion`, temporal rounds (`--temporal-upscalings {1,2}`), and the spatial epilogue (`--spatial-upscalings {1,2}`) |
| Diffusion video decoder | opt-in `--video-decoder diffusion` (experimental; tiled automatically above the decode budget, `--diffvae-tile` override); conv remains default |

`lipdub` lands on 2.5 once Lightricks publishes a 2.5 Dub-It LoRA.

### Conv VAE decode budget and auto tiling

`VideoDecoder.decode_and_stream` estimates the peak of a decode as **~750 bytes per output
pixel-frame** (`CONV_DECODE_BYTES_PER_PIXEL_FRAME`, measured on an M2 Pro 32 GB with the 2.5 q8
pack: 13.3 GB for 512×768×49, 10.2 GB for 768×1152×17; issue #142 measured 33.9 GB for
768×512×121 on an M3 Max) plus the fp32 accumulation buffers of the tiled path. The peak sits in
the last up-blocks at full pixel resolution — the previous block-3 estimate was ~80× too low and
the conv decoder effectively never tiled. When the estimate exceeds `LTX2_VAE_DECODE_BUDGET_GB`
(default half of unified memory) `_compute_decode_tiling` walks a ladder: temporal tiles from
upstream's default 80 frames / 24 overlap down to 40 frames, then spatial tiles 768/64 → 512/32 →
256/32 px (upstream `TileSizeConfig.default()` is 768/64) at 40 frames, then 16–32-frame tiles at
256 px as a last resort (a warning if even that exceeds the budget). MLX's allocator cache is
disabled for the duration of the decode (`decode_cache_limit`; opt out with
`LTX2_VAE_DECODE_KEEP_CACHE=1`): pixels are identical, only the free-list retention changes.
Spatial-only `TilingConfig`s decode correctly (they crashed before). Verbose runs print
`[vae-decode tiling] frames=… px=… est. X GB budget=Y GB` and the measured peak Metal memory.

Validated (M2 Pro 32 GB, 2.5 q8, `--distilled --low-ram --no-audio`, seed 5): 512×768×49 stays
untiled at the default 16 GB budget and is byte-identical (sha256) to the v0.15.7 render, 7.0 s
decode, 14.0 GB peak Metal memory (13.5 estimated); 768×1152×25 untiled 15.7 GB peak (15.4
estimated) vs forced tiled at an 8 GB budget (768/64 spatial, 2×2 tiles) 8.9 GB peak, 10.7 s vs
8.0 s, PSNR 45.0 dB, seam lines at most 1.8/255 mean abs diff (nothing visible); 768×1152×49 at
16 GB picks 40-frame × 768-px tiles: 8.8 GB peak (12.6 estimated), 23 s on a random latent.
Disabling the allocator cache left the pixels identical and the decode 20 % faster (9.2 → 7.2 s).

### Diffusion video decoder (`--video-decoder diffusion`, 2.5 packs, experimental)

Port of upstream `NADiffusionDecoder` (`vae_decoder_av.safetensors`, already in every 2.5 pack):
a Linear-only transformer decoder — four deterministic neighborhood-attention stages on the latent
grid with pixel-shuffle upsamples, then eight AdaLN-modulated diffusion blocks at pixel/4
resolution (kernel 11×11×11), one evaluation at `t = 1` on pure noise, `x0` output = pixels.
Reproduces upstream's **default** `chunked_eager` mode exactly: stage-5 attention runs on four
width slabs with a 5-cell halo, edge-replicated at the true image borders (the first/last 20 px
of each row differ from full-volume attention — same as upstream). Neighborhood attention is exact
blocked dense attention with a boolean window mask (`diffusion_decoder/neighborhood_attention.py`).
Tiled decode (upstream `diffusion_tiling.py`, ported in `diffusion_decoder/tiling.py`): stages 1–3
run once on the whole latent; stages 4–5 run per tile on the stage-4 grid (one cell = 2 frames ×
8 × 8 px) with recommended overlaps of 40 frames / 160 px, per-tile fresh noise (key
`seed + 30000 + tile_index`), trapezoid blending in an fp16 accumulator and temporal-group
streaming to ffmpeg. Tiling is automatic: the decode is untiled when its estimated activations
(`stage-5 tokens × 256 × 2 × 17.5` (calibrated on MLX, see the e2e numbers) + fp16 output) fit
`LTX2_VAE_DECODE_BUDGET_GB` (default: half of unified memory, shared with the conv decoder), otherwise the least-redundant tile on the (8, 32, 32) px grid ≥ 80 frames / 320 px
that fits is chosen. `--diffvae-tile FRAMES HEIGHT WIDTH` overrides it (0 = axis untiled);
`--diffvae-tile 0 0 0` forces one tile, the only case where the `LTX2_DIFFVAE_MAX_TOKENS` guard
(default 1,204,224) still applies. Overlaps make tiled decodes cost several times the untiled
token count (the `[diffvae tiling]` stderr line prints the redundancy factor); a bigger budget
means fewer, larger tiles. Tiled and untiled renders of the same seed differ in fine texture
(different noise), as upstream. The decoder runs in its weights' dtype (bf16 packs) whatever dtype the
caller's latent has and restores that dtype on the output, mirroring the conv decoder: an fp32 latent
(every conditioned render's sampler state ends fp32) would otherwise promote every activation and
double the peak. Decoder noise seed = `seed + 30000`; not
bit-comparable with torch's generator. Parity: per-stage torch goldens
(`tests/parity_diffvae_reference.py`, disposable env) at 1e-4 (det stages) / 1e-3 (diffusion).
Conv stays the default. `decode`/`tiled_decode` accept an optional `keyframes: DecodeKeyframes`
(DFR's stage-2 slots, threaded from `BasePipeline._decode_and_save_video`): the keyframe planes
are denormalised, offset by the decoder's own `type_emb` (distinguishes plane tokens from video
tokens in the shared weights) and projected through the same `conv_in`, then carried as a second
stream through stages 1–5 via `forward_*_with_keyframes`, mixing with the video stream only
inside `joint_na3d`'s softmax (`diffusion_decoder/keyframes.py`). `keyframes=None` is the exact
no-op plain path above. Key files: `model/video_vae/diffusion_decoder/`, `utils/blocks.py::_DiffusionVideoDecoder`.

E2E validated on the 2.5 q8 pack (M2 Pro 32 GB, `--low-ram`, distilled two-stage, seed 5).
At 384×576×25: conv 93.4s total (2.6s decode phase, ~11.8 GB peak RSS) vs diffusion 129.4s total
(39.1s decode phase, ~10.4 GB peak RSS); PSNR conv-vs-diffusion 39.25 dB, diffusion frame
visibly sharper on fine edges (flower petals) at matched latents/seed. Larger diffusion decodes
also complete: 512×768×25 (614,400 stage-5 tokens) in 175.3s total / 50.8s decode phase /
~11.3 GB peak RSS, and 512×768×49 (1,204,224 tokens) in 289.8s total / 102.5s decode phase /
~10.5 GB peak RSS. `na3d` materializes its accumulator once per block group, which bounds live
Metal buffers and is what lifted the earlier `[metal::malloc] Resource limit (499000) exceeded`
ceiling. 512×768×49 is the largest shape measured and is now the `LTX2_DIFFVAE_MAX_TOKENS`
default.

Tiling validated end to end on the same pack (M2 Pro 32 GB, `--distilled --low-ram --no-audio`,
seed 5). At 512×768×49 the default 16 GB budget decodes untiled, byte-identical (sha256) to the
pre-tiling decoder: 101.4s decode phase, 10.58 GB peak Metal memory. The same target forced to a
80/320/320 tile size splits into 1×3×4 = 12 tiles (redundancy ×5.1): 287.1s, 3.65 GB peak, PSNR
45.84 dB against the untiled decode with no seam visible (the seam-profile spikes don't line up
with tile boundaries). 512×768×97 untiled at a 12 GB budget — the calibration run, previously
refused by the token guard — takes 193.6s at 20.07 GB peak, which is what drove the stage-5 memory
coefficient recalibration above. 768×1152×49 at an 8 GB budget splits into 1×4×6 = 24 tiles
(redundancy ×5.0): 627.6s, 4.28 GB peak Metal memory, 11.25 GB max RSS. As with the untiled
decoder, tiled and untiled decodes of the same seed differ in fine texture (different per-tile
noise), matching upstream.

### Key Files

- `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/distilled.py` — `DistilledPipeline` (2.3/2.5 dispatch), `ANCESTRAL_*` constants.
- `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/utils/generation.py` — `is_ltx25_pack()`.
- `packages/ltx-core-mlx/src/ltx_core_mlx/text_encoders/gemma/encoders/encoder_configurator.py` — `select_text_encoder()`, `check_gemma_version()`.
- `packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/_base.py` — `BasePipeline._resolve_upsampler_path()` / `_load_upsampler()`, shared by the two-stage, distilled, ic-lora and lipdub pipelines (`_is_25: bool = False` class attribute; each pipeline sets it in `__init__` via `is_ltx25_pack`). `ICLoraPipeline` loads the upsampler in `generate()` only when the run upscales.
- `tests/test_ltx25_distilled.py` — routing, sigma-table, TeaCache-guard, upsampler-resolution tests.
