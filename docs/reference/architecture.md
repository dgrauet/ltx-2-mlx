# ltx-2-mlx — Architecture

Code layout, model architecture, weight format, conditioning, audio and guidance. Moved from the agent instructions; rules for agents and contributors stay in [AGENTS.md](../../AGENTS.md).

## Architecture

```
packages/
├── ltx-core-mlx/                          # ltx_core_mlx
│   └── src/ltx_core_mlx/
│       ├── color/                         # HDR colour science: hlg.py, primaries.py, yuv.py
│       ├── hdr.py                         # ACEScct working space + sRGB EOTF (HDR IC-LoRA)
│       ├── duration_head/                 # DurationHead (2.5 auto-duration)
│       │
│       ├── components/                    # Shared pipeline components
│       │   ├── guiders.py                 # Guidance strategies
│       │   ├── diffusion_steps.py         # Euler / res_2s / Euler-ancestral / CFG++ step primitives
│       │   ├── modality_tiling.py         # VideoModalityTiler, TiledLTXModel
│       │   └── patchifiers.py             # VideoLatentPatchifier, AudioPatchifier
│       │
│       ├── conditioning/                  # Latent conditioning system
│       │   ├── mask_utils.py              # build/update/resolve attention masks
│       │   ├── prompt_relay.py            # Prompt Relay (--segment) cross-attention masks (video + audio)
│       │   └── types/
│       │       ├── attention_strength_wrapper.py # Attention strength wrapping
│       │       ├── latent_cond.py         # LatentState, VideoConditionByLatentIndex
│       │       ├── keyframe_cond.py       # VideoConditionByKeyframeIndex
│       │       ├── keyframe_slots.py      # VideoGeneratedKeyframeSlots (2.5)
│       │       ├── reference_audio_cond.py # Audio reference conditioning (LipDub)
│       │       └── reference_video_cond.py # VideoConditionByReferenceLatent (IC-LoRA)
│       │
│       ├── guidance/                      # Guidance utilities
│       │   ├── nag.py                     # NAG (negative prompt without CFG): NAGConfig, NAGGuidance, the combine
│       │   └── perturbations.py           # Noise perturbation strategies
│       │
│       ├── loader/                        # Weight loading & LoRA fusion
│       │   ├── block_streaming.py         # BlockStreamer, StreamingLTXModel (--low-ram)
│       │   ├── helpers.py                 # Checkpoint metadata (version parser)
│       │   ├── fuse_loras.py              # LoRA weight fusion
│       │   ├── lora_adapters.py           # Unfused LoRAs: run-time adapters, and the fused / unfused rule
│       │   ├── primitives.py              # Loading primitives
│       │   ├── sd_ops.py                  # Safetensors loading operations
│       │   └── sft_loader.py              # Split safetensors loader
│       │
│       ├── model/
│       │   ├── audio_vae/                 # Audio VAE + vocoder + BWE
│       │   │   ├── audio_vae.py           # AudioVAEDecoder, AudioResBlock, AudioAttnBlock
│       │   │   ├── encoder.py             # AudioVAEEncoder
│       │   │   ├── vocoder.py             # BigVGANVocoder, SnakeBeta, Activation1d
│       │   │   ├── bwe.py                 # VocoderWithBWE, HannSincResampler, MelSTFT
│       │   │   └── processor.py           # AudioProcessor (STFT + mel filterbank)
│       │   │
│       │   ├── transformer/               # Diffusion Transformer (DiT)
│       │   │   ├── model.py               # LTXModel, X0Model, LTXModelConfig
│       │   │   ├── modality.py            # Modality dataclass (tiling I/O)
│       │   │   ├── transformer.py         # BasicAVTransformerBlock (joint audio+video)
│       │   │   ├── attention.py           # Multi-head attention + RoPE + per-head gating
│       │   │   ├── feed_forward.py        # Gated MLP blocks
│       │   │   ├── rope.py                # Rotary position embeddings (SPLIT type)
│       │   │   ├── adaln.py               # AdaLayerNormSingle (9-param)
│       │   │   └── timestep_embedding.py  # Sinusoidal + MLP timestep encoding
│       │   │
│       │   ├── upsampler/                 # Neural latent upscaler
│       │   │   └── model.py               # LatentUpsampler, SpatialRationalResampler
│       │   │
│       │   └── video_vae/                 # Video VAE
│       │       ├── video_vae.py           # VideoDecoder (streaming), VideoEncoder
│       │       ├── diffusion_decoder/     # NADiffusionDecoder (2.5 --video-decoder diffusion)
│       │       ├── convolution.py         # Conv3dBlock (causal + reflect padding)
│       │       ├── resnet.py              # ResBlock3d, ResBlockStage
│       │       ├── sampling.py            # DepthToSpaceUpsample, pixel_shuffle_3d
│       │       ├── tiling.py              # Tiled VAE encoding/decoding
│       │       ├── normalization.py       # pixel_norm (RMS)
│       │       └── ops.py                 # PerChannelStatistics
│       │
│       ├── text_encoders/                 # Text encoding (Gemma 3 on 2.3, Gemma 4 on 2.5)
│       │   └── gemma/
│       │       ├── embeddings_connector.py  # Embeddings1DConnector (RoPE + registers)
│       │       ├── feature_extractor.py     # GemmaFeaturesExtractorV2 (video/audio projections)
│       │       ├── gemma4.py, gemma4_config.py # Gemma 4 text tower (2.5 packs)
│       │       └── encoders/
│       │           ├── base_encoder.py      # Gemma 3 12B wrapper via mlx-lm
│       │           ├── gemma4_encoder.py    # Gemma 4 encoder (2.5 packs)
│       │           ├── encoder_configurator.py # select_text_encoder (Gemma 3 vs 4)
│       │           └── prompts/             # System prompt templates
│       │               ├── gemma_t2v_system_prompt.txt
│       │               └── gemma_i2v_system_prompt.txt
│       │
│       └── utils/
│           ├── diffusion.py   # to_velocity / to_denoised
│           ├── positions.py   # compute_video_positions, compute_audio_positions
│           ├── weights.py     # load_split_safetensors, apply_quantization
│           ├── memory.py      # aggressive_cleanup, get_memory_stats
│           ├── image.py       # prepare_image_for_encoding
│           ├── audio.py       # Audio processing utilities
│           └── ffmpeg.py      # find_ffmpeg, probe_video_info
│
├── ltx-pipelines-mlx/                    # ltx_pipelines_mlx
│   └── src/ltx_pipelines_mlx/
│       ├── _base.py                       # BasePipeline (private composition facade)
│       ├── ti2vid_one_stage.py            # TI2VidOneStagePipeline (dev one-stage + CFG, full target res)
│       ├── ti2vid_two_stages.py           # Two-stage: half res → upscale → refine
│       ├── ti2vid_two_stages_hq.py        # Two-stage HQ variant
│       ├── distilled.py                   # DistilledPipeline (2.3 / 2.5 dispatch, _stage1 / _stage2)
│       ├── dfr.py                         # DFRPipeline (generate --dfr, 2.5)
│       ├── dfr_layout.py                  # DFR canvas + temporal tile plan
│       ├── a2vid_two_stage.py             # Audio-to-video two-stage pipeline
│       ├── a2vid_distilled.py             # Audio-to-video on the distilled path (a2v --distilled)
│       ├── retake.py                      # RetakePipeline: regenerate a time segment + extend (append/prepend)
│       ├── extend_distilled.py            # ExtendDistilledPipeline (extend --distilled: chunk-style continuation)
│       ├── ic_lora.py                     # IC-LoRA reference-based generation
│       ├── iclora_utils.py                # Shared IC-LoRA helpers (metadata, reference conditioning)
│       ├── hdr_ic_lora.py                 # HDRICLoraPipeline (ACEScct SDR-to-HDR, 2.5)
│       ├── lipdub.py                      # LipDubPipeline
│       ├── scheduler.py                   # DISTILLED_SIGMAS, STAGE_2_SIGMAS
│       ├── cli.py                         # CLI entry point
│       ├── scripts/                       # TeaCache calibration + polyfit
│       └── utils/
│           ├── samplers.py                # Sampling loops (Euler, ancestral, CFG++, res_2s, guided)
│           ├── constants.py               # Pipeline constants (guidance params)
│           ├── res2s.py                   # res_2s second-order solver coefficients (phi functions)
│           ├── blocks.py                  # Model-component blocks (encoders, decoders, DurationPredictor)
│           ├── _orchestration.py          # Multi-component flows shared across pipelines
│           ├── helpers.py, types.py       # Upstream-named orchestration helpers + types
│           ├── args.py                    # Multi-image I2V input parsing
│           ├── generation.py              # is_ltx25_pack
│           ├── media_io.py                # Image / video / audio I/O
│           ├── hdr_media.py               # HDR input / EXR / HLG I/O
│           ├── estimate.py                # [estimate] cost lines
│           ├── progress.py                # [phase] markers
│           ├── stepwise.py                # Stepwise previews
│           └── watchdog.py                # macOS GPU-watchdog failure recognition
│
└── ltx-trainer/                           # ltx_trainer_mlx
    └── src/ltx_trainer_mlx/
        ├── trainer.py                     # Main training loop
        ├── config.py                      # Training configuration
        ├── config_display.py              # Config pretty-printing
        ├── datasets.py                    # Dataset loading and processing
        ├── model_loader.py                # Model loading for training
        ├── quantization.py                # Training-time quantization
        ├── timestep_samplers.py           # Timestep sampling strategies
        ├── captioning.py                  # Auto-captioning utilities
        ├── validation_sampler.py          # Validation sampling during training
        ├── gemma_8bit.py                  # 8-bit Gemma encoder for training
        ├── gpu_utils.py                   # GPU/Metal memory utilities
        ├── hf_hub_utils.py                # HuggingFace Hub integration
        ├── progress.py                    # Training progress tracking
        ├── video_utils.py                 # Video processing for training
        ├── utils.py                       # General training utilities
        └── training_strategies/           # Pluggable training strategies
            ├── base_strategy.py           # Base strategy interface
            ├── text_to_video.py           # T2V training strategy
            └── video_to_video.py          # V2V training strategy
```

## LTX-2.3 Model Architecture

- **Type**: Diffusion Transformer (DiT), ~22B params (upstream naming `ltx-2.3-22b-*`), joint audio+video single-pass
- **Transformer**: 48 layers × 32 heads × 128-dim = 4096-dim (video), 32 heads × 64-dim = 2048-dim (audio)
- **VAE**: Temporal 8×, Spatial 32× compression → 128-channel latent
- **Text encoder**: Gemma 3 12B → dual projections (video 4096-dim, audio 2048-dim) via Embeddings1DConnector
- **Vocoder**: BigVGAN v2 with SnakeBeta activation (log-scale alpha/beta) + anti-aliased resampling
- **BWE**: Residual bandwidth extension (base 16kHz → Hann-sinc 3× resample → causal MelSTFT → BWE generator → 48kHz)
- **Distilled**: 8 steps (predefined sigma schedule), no classifier-free guidance

### Key Shapes

| Component | Input | Output |
|-----------|-------|--------|
| Text encoder | token_ids (1, 1024) | video_embeds (1, 1024, 4096), audio_embeds (1, 1024, 2048) |
| Transformer (video) | latent (B, F×H×W, 128) | velocity (B, F×H×W, 128) |
| Transformer (audio) | latent (B, T, 128) | velocity (B, T, 128) |
| Video VAE decoder | latent (B, 128, F', H', W') | pixels (B, 3, F, H, W) |
| Audio VAE decoder | latent (B, 8, T, 16) | mel (B, 2, T', 64) |
| Vocoder | mel (B, 2, T', 64) | waveform (B, 2, T_audio) @ 16kHz |
| BWE | waveform 16kHz | waveform 48kHz |
| Upsampler | latent (B, 128, F, H, W) | latent (B, 128, F, 2H, 2W) |

The DiT also runs video-only: `LTXModel` / `X0Model` and the Euler loop accept `audio_state=None` (#181), which `hdr-ic-lora` uses.

### Audio Token Count

Audio tokens per video: `round(num_pixel_frames / fps * 25)` where 25 = sample_rate(16000) / hop_length(160) / downsample_factor(4).

## Weight Format

Weights are pre-converted by [mlx-forge](https://github.com/dgrauet/mlx-forge) and hosted on HuggingFace. This package only **loads** weights — it never converts them.

### Available Variants

| Variant | HuggingFace | Size | Notes |
|---------|-------------|------|-------|
| bf16 | [dgrauet/ltx-2.3-mlx](https://huggingface.co/dgrauet/ltx-2.3-mlx) | ~42GB | Full precision, fits 32GB with `--low-ram`, 64GB+ otherwise. For >4s HD or 1080p: stack with `--tile-spatial 2`. |
| int8 | [dgrauet/ltx-2.3-mlx-q8](https://huggingface.co/dgrauet/ltx-2.3-mlx-q8) | ~26GB | Recommended for 32GB+; fits 16GB with `--low-ram`. Stack with tiling for HD on Mac Studio. |
| int4 | [dgrauet/ltx-2.3-mlx-q4](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4) | ~12GB | Lower quality, fits 16GB |

LTX-2.5 packs (same variant semantics; carry the Gemma-4 text tower, conv VAE pair and DurationHead):

| Variant | HuggingFace | Size | Notes |
|---------|-------------|------|-------|
| bf16 | [dgrauet/ltx-2.5-mlx](https://huggingface.co/dgrauet/ltx-2.5-mlx) | ~120GB | Full precision (dev + distilled + Gemma-4 in bf16); needs `--low-ram` on 32GB |
| int8 | [dgrauet/ltx-2.5-mlx-q8](https://huggingface.co/dgrauet/ltx-2.5-mlx-q8) | ~75GB | Recommended; validated e2e on all 2.5 pipelines |
| int4 | [dgrauet/ltx-2.5-mlx-q4](https://huggingface.co/dgrauet/ltx-2.5-mlx-q4) | ~47GB | Lower quality; validated (contracts + deterministic distilled render, ~97s/render) |

### MLX Layout Conventions

| Layer Type | PyTorch | MLX | Notes |
|-----------|---------|-----|-------|
| Linear | (O, I) | (O, I) | No transpose |
| Conv1d | (O, I, K) | (O, K, I) | Pre-converted by mlx-forge |
| Conv2d | (O, I, H, W) | (O, H, W, I) | Pre-converted |
| Conv3d | (O, I, D, H, W) | (O, D, H, W, I) | Pre-converted |
| ConvTranspose1d | (I, O, K) | (O, K, I) | Pre-converted by mlx-forge |
| Norm layers | (D,) | (D,) | No transpose |

**All weights must be in MLX format on disk.** If a weight file contains PyTorch-format tensors, fix it in mlx-forge — don't work around it here.

### Config Corrections

| Parameter | config.json | Actual | Evidence |
|-----------|-------------|--------|----------|
| `cross_attention_adaln` | `false` | **`true`** | Weights have 9 AdaLN params + `prompt_scale_shift_table` per block |

### Quantization

- The standard int8 pack quantizes only `nn.Linear` layers inside `transformer_blocks` with `group_size=64`.
- Non-quantizable (must stay bf16): `adaln_single`, `proj_out`, `patchify_proj`, connectors, VAE, vocoder
- MLX can only quantize Linear and Embedding — never Conv layers
- A checkpoint can mix floating-point layers with affine quantization (2, 3, 4, 5, 6 or 8 bits, group sizes 32/64/128), MXFP4, MXFP8 and NVFP4.
- Loaders and LoRA fusion derive `(bits, group_size, mode)` per quantized layer. In `utils/weights.py`, `derive_quant_params` checks the packed weight and scale shapes against the input width. `infer_quant_mode` uses those parameters, the scale dtype and the presence of `biases` to identify the format.

### Split Safetensors

| File | Prefix | Content |
|------|--------|---------|
| `transformer.safetensors` | `transformer.` | DiT blocks (quantized) |
| `connector.safetensors` | N/A | Text embeddings connectors |
| `vae_decoder.safetensors` | `vae_decoder.` | Video VAE decoder + per-channel stats |
| `vae_encoder.safetensors` | `vae_encoder.` | Video VAE encoder + per-channel stats |
| `audio_vae.safetensors` | `audio_vae.` | Audio VAE decoder + per-channel stats |
| `vocoder.safetensors` | `vocoder.` | Base vocoder + BWE generator + mel STFT |
| `spatial_upscaler_x2_v1_1.safetensors` | N/A | 2x spatial upsampler |
| `spatial_upscaler_x1_5_v1_0.safetensors` | N/A | 1.5x spatial upsampler |
| `temporal_upscaler_x2_v1_0.safetensors` | N/A | 2x temporal upsampler |
| `transformer-dev.safetensors` / `transformer-distilled.safetensors` | `transformer.` | Dev and pre-fused distilled DiT (two-stage, `--low-ram` stage swap; possibly versioned, e.g. `-1.1`) |
| `text_encoder.safetensors` (+ `text_encoder_config.json`) | `text_encoder.` | Gemma-4 text tower (2.5 only) |
| `duration_head.safetensors` | `duration_head.` | DurationHead (2.5 only) |
| `vae_decoder_conv.safetensors` / `vae_encoder_conv.safetensors` | `vae_decoder_conv.` / `vae_encoder_conv.` | Conv video VAE (2.5 only; replaces `vae_decoder` / `vae_encoder`) |
| `vae_decoder_av.safetensors` | `vae_decoder_av.` | Diffusion video decoder (2.5 only) |
| `spatial_upscaler_x2_v1_0.safetensors` | N/A | 2x spatial upsampler (2.5 packs) |

### Key Remapping (mlx-forge)

Applied during weight conversion, not at load time:

| PyTorch Key Pattern | MLX Key Pattern | Context |
|---------------------|-----------------|---------|
| `ff.net.0.proj.*` | `ff.proj_in.*` | Feed-forward input |
| `ff.net.2.*` | `ff.proj_out.*` | Feed-forward output |
| `attn.to_out.0.*` | `attn.to_out.*` | Main transformer attention (removes Sequential) |
| `_mean_of_means` | `mean_of_means` | Audio VAE stats (MLX `_` prefix = private) |
| `_std_of_means` | `std_of_means` | Audio VAE stats |

Note: Connector attention **keeps** Sequential wrapping (`to_out.0.*` stays).

## Conditioning System

### Core Types
- `LatentState(latent, clean_latent, denoise_mask, positions?, attention_mask?)` — generation state
- `denoise_mask`: `1.0` = denoise (generate), `0.0` = preserve (keep clean)
- `positions`: (B, N, num_axes) pixel-space positions for RoPE
- `attention_mask`: (B, N, N) optional self-attention mask [0,1]
- `frozen`: `True` marks a stream that is conditioning only (upstream `LatentState.frozen`); it always carries an
  all-zero `denoise_mask`. `create_noised_state(..., frozen=True)` builds one. Set where upstream sets
  `frozen=True`: a2v audio (both stages), lipdub stage-2 audio, `--two-stage` stage-2 audio (upstream v1.4.0
  `freeze_audio=True`; not with `--refine-audio`), retake audio with `--no-regen-audio`.

### Frozen streams and per-modality sigma
Upstream gives each modality its own `Modality.sigma` and forces it to 0 for a frozen stream
(`modality_from_latent_state`). That sigma drives the modality's **prompt AdaLN** and the **other**
modality's **cross-attention gate** (the A→V gate on the video side reads the audio sigma, the V→A gate
reads the video sigma). `LTXModel.__call__` takes optional `video_sigma` / `audio_sigma` (default: the
global `timestep`); the four sampler loops pass `0` for a frozen state on every pass (CFG / STG /
modality passes, both res_2s evaluations) and pass nothing otherwise, so renders without a frozen stream
are byte-identical. Per-token timesteps (`sigma * denoise_mask`) already zeroed the frozen stream's
9-param AdaLN and x0. a2v stage 2 additionally used to re-noise its audio (`sigma=start_sigma`, all-ones
mask) and denoise it with the video; it is now frozen like upstream (`frozen=True, noise_scale=0.0`).
Before this fix the prompt AdaLNs and both gates saw the step sigma: **a2v,
lipdub stage 2 and retake `--no-regen-audio` outputs shift** (a2v q8 512×768×49 seed 5: PSNR 20.8 dB vs
the old render; the muxed audio is unchanged by construction — a2v muxes the input wav, retake
`--no-regen-audio` already preserved it; retake `--no-regen-audio` on a 49-frame clip, latent frames 2-4: 50.1 dB,
audio identical; `--distilled` byte-identical).

### Conditioning Items
- `VideoConditionByLatentIndex(frame_indices, clean_latent, strength)` — replace tokens at frame index (I2V)
- `VideoConditionByKeyframeIndex(indices, latents, positions, strength)` — append tokens (interpolation)
- `VideoConditionByReferenceLatent(latent, positions, downscale_factor, strength)` — append reference (IC-LoRA)
- `TemporalRegionMask(start_frame, end_frame)` — time-range masking (retake)

### Attention Mask System
- `mask_utils.build_attention_mask()` — block-structured (B, N+M, N+M) mask
- `mask_utils.update_attention_mask()` — incremental mask building for conditioning items
- Conditioning items call `update_attention_mask` when appending tokens

### Diffusion Loop
```python
# denoise_loop resolves positions/attention_mask from LatentState automatically
# Per-step: video_timesteps = sigma * denoise_mask (preserved regions get sigma=0)
# Per-step: x0 = apply_denoise_mask(x0, clean_latent, mask) → blend before Euler step
# Noising: noise_latent_state() blends clean*(1-mask) + noisy*mask
```

## Audio Pipeline

### Full Chain
```
Audio latent (B, 8, T, 16)
    → Audio VAE decoder (causal Conv2d + PixelNorm + AttnBlock) → mel (B, 2, T', 64)
    → BigVGAN v2 vocoder (SnakeBeta log-scale + anti-aliased) → waveform @ 16kHz
    → BWE (Hann-sinc 3× resample + causal MelSTFT + BigVGAN residual) → waveform @ 48kHz
```

### Key Implementation Details
- **SnakeBeta**: weights stored in log-scale, forward applies `exp(alpha)` and `exp(beta)`
- **Audio VAE Conv2d**: causal padding on height axis (time), reflect padding NOT used (zeros)
- **Audio VAE upsample**: drop first row after causal conv for temporal alignment
- **BWE resampler**: Hann-windowed sinc, 43 taps, rolloff=0.99 (NOT Kaiser)
- **BWE MelSTFT**: causal left-only padding (352, 0), NOT symmetric
- **BWE generator**: `apply_final_activation=False` (no tanh on residual)

## Guidance System (STG / CFG / Modality)

The non-distilled (dev) model uses multi-modal guidance with up to 4 forward passes per step:

| Pass | Purpose | Controlled By |
|------|---------|--------------|
| Conditioned | Normal generation | Always runs |
| Unconditional | CFG (classifier-free guidance) | `cfg_scale != 1.0` |
| Perturbed | STG (spatio-temporal guidance) | `stg_scale != 0.0` |
| Modality-isolated | Cross-modal guidance | `modality_scale != 1.0` |

Default reference params (LTX_2_3_PARAMS): `cfg_scale=3.0`, `stg_scale=1.0`, `stg_blocks=[28]`, `rescale_scale=0.7`, `modality_scale=3.0`. Audio: `cfg_scale=7.0`.
HQ params (LTX_2_3_HQ_PARAMS): `cfg_scale=3.0`, `stg_scale=0.0`, `stg_blocks=[]`, `rescale_scale=0.45`. Audio: `cfg_scale=7.0`, `rescale_scale=1.0`.

**`stg_scale` defaults differ by pipeline**: the dev + CFG pipelines (`--two-stage`, `--one-stage`, `a2v`, `retake`/`extend`) default to `stg_scale=1.0` (`ti2vid_two_stages.py:417`, `retake.py:64` `DEFAULT_STG_SCALE`; guidance params in `utils/constants.py`); `--two-stages-hq` defaults to `stg_scale=0.0` (`ti2vid_two_stages_hq.py:113`). STG requires a 3rd forward pass per step. On 32GB Mac, this causes OOM for videos longer than ~33 frames at 480x704. Pass `--stg-scale 0` on 32GB machines for long clips.

**Memory impact**: Each extra pass doubles/triples/quadruples memory. On 32GB Mac with dev model at 480x704: CFG-only supports ~97 frames at half-res (two-stage), full guidance (4 passes) supports ~17 frames.

**Distilled paths (CFG 1)**: no unconditional pass; a negative prompt acts only through NAG (`--nag`, inside the text cross-attentions; see "Negative prompt without CFG: NAG").

**STG perturbation masks**: Self-attention masks are 4D `(B,1,1,1)` for use inside attention where tensors are `(B,H,N,D)`. Cross-modal masks (A2V/V2A) are 3D `(B,1,1)` for use outside attention where outputs are `(B,N,dim)`. Mixing these up causes silent shape corruption via broadcasting.
