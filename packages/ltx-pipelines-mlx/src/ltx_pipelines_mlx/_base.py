"""Shared base class for LTX-2 pipelines — composition blocks + proxy properties + common helpers.

Private to ``ltx_pipelines_mlx``. Each public pipeline class
(``TI2VidOneStagePipeline``, ``TI2VidTwoStagesPipeline``, ``ICLoraPipeline``,
``A2VidPipelineTwoStage``, ``RetakePipeline``, …) subclasses this facade and
implements its own ``generate_*`` + ``generate_and_save`` entry points. The
facade itself does not define a generation method — matching the upstream
Lightricks/LTX-2 design where each pipeline file owns its API.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx

from ltx_core_mlx.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
from ltx_core_mlx.conditioning.types.latent_cond import LatentState
from ltx_core_mlx.guidance.nag import NAGConfig, NAGGuidance
from ltx_core_mlx.loader.lora_adapters import LORA_MODE_AUTO, lora_mode_from_env, resolve_lora_mode
from ltx_core_mlx.model.audio_vae.audio_vae import AudioVAEDecoder
from ltx_core_mlx.model.audio_vae.bwe import VocoderWithBWE
from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig, compute_dtype_from_env
from ltx_core_mlx.model.transformer.sparse_attention import sol_taus_from_env
from ltx_core_mlx.model.upsampler import LatentUpsampler
from ltx_core_mlx.model.video_vae.video_vae import VideoDecoder, VideoEncoder
from ltx_core_mlx.text_encoders.gemma.encoders.base_encoder import GemmaLanguageModel
from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
from ltx_core_mlx.utils.memory import aggressive_cleanup
from ltx_core_mlx.utils.weights import (
    apply_quantization,
    load_split_safetensors,
    validate_config_matches_weights,
)
from ltx_pipelines_mlx.utils.blocks import (
    DurationPredictor,
    require_num_frames_source,
    resolve_num_frames,
    snap_num_frames,
)
from ltx_pipelines_mlx.utils.constants import DEFAULT_NEGATIVE_PROMPT
from ltx_pipelines_mlx.utils.helpers import has_generated_keyframes
from ltx_pipelines_mlx.utils.progress import phase
from ltx_pipelines_mlx.utils.types import AutoDuration

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ltx_core_mlx.conditioning.prompt_relay import PromptRelayInput
    from ltx_core_mlx.model.video_vae.diffusion_decoder.keyframes import DecodeKeyframes
    from ltx_pipelines_mlx.utils.samplers import OnStepFn
    from ltx_pipelines_mlx.utils.stepwise import StepwisePreview


def mark_run_loras(dit: object, applied: bool = True) -> None:
    """Note on the transformer itself that a run applied LoRAs to it (or removed them).

    The transformer stays resident between two ``generate`` calls. The note is kept on the model, so it goes
    away with it: a transformer that was freed and loaded again starts without it. LoRAs applied while loading
    (``_pending_loras``) are part of the clean model and are not noted.
    """
    object.__setattr__(dit, "_run_loras", applied)


def has_run_loras(dit: object) -> bool:
    """Whether :func:`mark_run_loras` noted LoRAs on ``dit`` (``False`` for ``None``)."""
    return getattr(dit, "_run_loras", False) is True


def apply_compute_dtype_from_env(dit: LTXModel) -> LTXModel:
    """Apply ``LTX2_COMPUTE_DTYPE`` to a freshly loaded DiT (unset: no change).

    Args:
        dit: The loaded ``LTXModel`` or ``StreamingLTXModel``.

    Returns:
        ``dit``, with its compute dtype set when the variable asks for one.
    """
    dtype = compute_dtype_from_env()
    if dtype is not None:
        dit.set_compute_dtype(dtype)
    return dit


def unfused_loras_requested(lora_mode: str, low_ram_streaming: bool) -> bool:
    """Whether to attach LoRAs to a **resident** DiT as run-time adapters instead of fusing them.

    Under ``--low-ram`` this is ``False``: the streamed path takes the mode through
    :class:`~ltx_core_mlx.loader.block_streaming.BlockLoraSource` instead (``fuse=False`` sources feed
    run-time adapters on the streamed block, see :func:`streamed_lora_fuse`).

    Args:
        lora_mode: The resolved mode, ``"fused"`` or ``"unfused"``
            (:func:`~ltx_core_mlx.loader.lora_adapters.resolve_lora_mode`), not the raw setting.
        low_ram_streaming: Whether the pipeline streams the DiT blocks.

    Returns:
        ``True`` when the resident DiT should get adapters instead of an in-place fusion.
    """
    return lora_mode == "unfused" and not low_ram_streaming


def streamed_lora_fuse(lora_mode: str) -> bool:
    """``BlockLoraSource(fuse=...)`` for a task LoRA streamed under ``--low-ram``.

    ``fused`` fuses each block's delta at bind (dequantize, add, re-quantize); ``unfused`` feeds the
    factors to run-time adapters on the streamed block, so the quantized weights stay as stored.
    The distilled LoRA is always fused (rank 384 / 450 on every block linear). ``lora_mode`` is the
    resolved mode, as for :func:`unfused_loras_requested`.
    """
    return lora_mode != "unfused"


def reject_negative_prompt(negative_prompt: str | None, pipeline_name: str) -> None:
    """Raise if a negative prompt is passed to a pipeline without CFG.

    Distilled-sampler pipelines never run an unconditional pass, so a
    negative prompt would be silently ignored. Refuse it instead.

    Args:
        negative_prompt: The user-supplied negative prompt (``None`` = not set).
        pipeline_name: Pipeline class name, used in the error message.

    Raises:
        ValueError: If ``negative_prompt`` is not ``None``.
    """
    if negative_prompt is not None:
        raise ValueError(
            f"negative_prompt requires a CFG pipeline; {pipeline_name} uses the distilled "
            "sampler (no classifier-free guidance). Use a dev pipeline (one-stage, two-stage, "
            "two-stages-hq), pass nag=NAGConfig() to apply it through Normalized Attention "
            "Guidance, or drop negative_prompt."
        )


def resolve_distilled_nag(negative_prompt: str | None, nag: NAGConfig | None, pipeline_name: str) -> NAGConfig | None:
    """Validate a negative prompt on a CFG-less (distilled) pipeline, before any model load.

    Without CFG the only way a negative prompt acts is NAG, which is opt-in: ``negative_prompt``
    without ``nag`` is refused (:func:`reject_negative_prompt`) rather than silently switched to
    a different mechanism, and ``nag`` without ``negative_prompt`` has nothing to guide away from.

    Args:
        negative_prompt: The user-supplied negative prompt (``None`` = not set; ``""`` is a prompt).
        nag: The NAG settings, or ``None`` (NAG off).
        pipeline_name: Pipeline class name, used in the error messages.

    Returns:
        ``nag`` when it is set and active, ``None`` when NAG is off or ``nag.scale == 1``
        (the identity: nothing is encoded or computed).

    Raises:
        ValueError: On a negative prompt without NAG, or NAG without a negative prompt.
    """
    if nag is None:
        reject_negative_prompt(negative_prompt, pipeline_name)
        return None
    if negative_prompt is None:
        raise ValueError(f"nag needs a negative_prompt on {pipeline_name}: NAG guides away from that prompt.")
    return nag if nag.active else None


class BasePipeline:
    """Shared facade for all LTX-2 pipelines.

    Owns the composition blocks (prompt encoder, image/audio conditioners,
    decoders), proxy properties for legacy ``self.text_encoder`` /
    ``self.vae_*`` attribute access, and the common load / encode / decode
    helpers. Concrete generation logic lives on subclasses
    (``TI2VidOneStagePipeline``, ``TI2VidTwoStagesPipeline``, etc.) which
    define their own ``generate_*`` + ``generate_and_save`` entry points.

    Args:
        model_dir: Path to model weights or HuggingFace repo ID.
        low_memory: If True, aggressively free memory between stages.
        low_ram_streaming: If True, stream transformer blocks from
            mmap'd safetensors instead of materializing all 48 blocks.
            Cuts transformer peak RSS from ~10-12 GB (q8) or ~22 GB
            (bf16) to ~0.6 GB. Adds ~48 sync points per forward, so
            slightly slower per step. Compatible with ``_pending_loras``
            via per-block ``BlockLoraSource`` bind-time fusion.
        verbose: If True (default), print phase markers to stderr around
            long silent stages (Gemma load/encode, transformer load,
            decoder load, video decode). CLI maps this from ``--quiet``.
    """

    #: Whether the checkpoint is an LTX-2.5 weight pack. Declared here (not just
    #: on subclasses) so shared helpers like ``_check_teacache_supported`` can
    #: read it safely regardless of which pipeline family sets it.
    _is_25: bool = False
    #: ``False`` skips audio decoders (load + decode + mux) and writes an mp4
    #: with no audio track (``generate --no-audio``, #126). Set by the CLI
    #: after construction, like ``verbose`` / ``stepwise``. Video is unchanged.
    generate_audio: bool = True
    #: Video VAE decoder backend -- ``"conv"`` (default) or ``"diffusion"``
    #: (LTX-2.5 ``NADiffusionDecoder``, opt-in, ``generate --video-decoder``).
    #: Set by the CLI after construction, like ``generate_audio`` / ``verbose``.
    video_decoder: str = "conv"
    #: ``--diffvae-tile`` override for the diffusion decoder (``None`` = automatic
    #: sizing from the decode budget). Set by the CLI after construction.
    diffvae_tile: tuple[int, int, int] | None = None
    #: ``(B, C, K, H, W)`` latent of the generated keyframe slots from the last
    #: stage-1 run (``generate --num-generated-keyframes``), or ``None``. Not
    #: decoded by the standard pipelines; kept for keyframe-aware consumers (DFR).
    generated_keyframes: mx.array | None = None

    def __init__(
        self,
        model_dir: str,
        gemma_model_id: str = "mlx-community/gemma-3-12b-it-4bit",
        low_memory: bool = True,
        low_ram_streaming: bool = False,
        verbose: bool = True,
    ):
        self.model_dir = self._resolve_model_dir(model_dir)
        self._gemma_model_id = gemma_model_id
        self.low_memory = low_memory
        self.low_ram_streaming = low_ram_streaming
        self.verbose = verbose
        self._loaded = False
        # LTX2_LORA_MODE is parsed here so a bad value fails before any work: it is only consulted
        # when a LoRA is attached, which for --dfr is after stage 1. Unset gives "auto": each call site
        # then resolves it from the bit width of the layers its LoRAs target (resolve_lora_mode).
        self.lora_mode = lora_mode_from_env()
        # LTX2_SOL_TAU: block-sparse video self-attention in the distilled stage 2 (None = dense, the default).
        # Parsed here so a malformed value fails before any model load.
        self.sol_taus = sol_taus_from_env()

        if self.low_ram_streaming:
            # Disable Metal heap cache before any allocation. With cache enabled,
            # MLX retains "recently freed" buffers in a heap that defeats
            # streaming on macOS unified memory. Setting before any module load
            # ensures Gemma + decoder allocations also benefit.
            mx.set_cache_limit(0)

        self._dev_transformer: str | None = None

        # Composition blocks — own each component's load/free lifecycle. The
        # ``self.text_encoder`` / ``self.vae_encoder`` / etc. attributes
        # below are properties that proxy these blocks for backward compat
        # with subclasses that read/write them directly.
        from ltx_pipelines_mlx.utils.blocks import (
            AudioConditioner as _AudioConditionerBlock,
        )
        from ltx_pipelines_mlx.utils.blocks import (
            AudioDecoder as _AudioDecoderBlock,
        )
        from ltx_pipelines_mlx.utils.blocks import (
            ImageConditioner as _ImageConditionerBlock,
        )
        from ltx_pipelines_mlx.utils.blocks import (
            PromptEncoder as _PromptEncoderBlock,
        )
        from ltx_pipelines_mlx.utils.blocks import (
            VideoDecoder as _VideoDecoderBlock,
        )

        self.prompt_encoder = _PromptEncoderBlock(self.model_dir, gemma_model_id)
        self.image_conditioner = _ImageConditionerBlock(self.model_dir)
        self.audio_conditioner = _AudioConditionerBlock(self.model_dir)
        self.video_decoder_block = _VideoDecoderBlock(self.model_dir, verbose=self.verbose)
        self.audio_decoder_block = _AudioDecoderBlock(self.model_dir)

        self.dit: LTXModel | None = None
        self.video_patchifier = VideoLatentPatchifier()
        self.audio_patchifier = AudioPatchifier()

        # Stepwise previews. Set by the CLI after construction (like ``verbose``);
        # None means no previews and zero cost in the denoising loops.
        self.stepwise: StepwisePreview | None = None

        # Auto-duration: built once, lazily degrading to None on packs without
        # DurationHead weights (anything predating 2.5 / gemma4). A few MB when
        # present, so no memory-pressure motivation to defer construction.
        self._duration_predictor: DurationPredictor | None = DurationPredictor.from_checkpoint(self.model_dir)

    # -------------------- proxy properties to blocks --------------------
    # Subclasses still read/write these as direct attributes; the property
    # tier proxies them onto the underlying composition blocks so memory
    # frees propagate (e.g. ``self.text_encoder = None`` releases the
    # block's strong ref too).

    @property
    def text_encoder(self) -> GemmaLanguageModel | None:
        return self.prompt_encoder._text_encoder

    @text_encoder.setter
    def text_encoder(self, value: GemmaLanguageModel | None) -> None:
        self.prompt_encoder._text_encoder = value

    @property
    def feature_extractor(self) -> GemmaFeaturesExtractorV2 | None:
        return self.prompt_encoder._feature_extractor

    @feature_extractor.setter
    def feature_extractor(self, value: GemmaFeaturesExtractorV2 | None) -> None:
        self.prompt_encoder._feature_extractor = value

    @property
    def vae_encoder(self) -> VideoEncoder | None:
        return self.image_conditioner._encoder

    @vae_encoder.setter
    def vae_encoder(self, value: VideoEncoder | None) -> None:
        self.image_conditioner._encoder = value

    @property
    def vae_decoder(self) -> VideoDecoder | None:
        return self.video_decoder_block._decoder

    @vae_decoder.setter
    def vae_decoder(self, value: VideoDecoder | None) -> None:
        self.video_decoder_block._decoder = value

    @property
    def audio_decoder(self) -> AudioVAEDecoder | None:
        return self.audio_decoder_block._audio_decoder

    @audio_decoder.setter
    def audio_decoder(self, value: AudioVAEDecoder | None) -> None:
        self.audio_decoder_block._audio_decoder = value

    @property
    def vocoder(self) -> VocoderWithBWE | None:
        return self.audio_decoder_block._vocoder

    @vocoder.setter
    def vocoder(self, value: VocoderWithBWE | None) -> None:
        self.audio_decoder_block._vocoder = value

    @property
    def audio_encoder(self) -> object | None:
        return self.audio_conditioner._encoder

    @audio_encoder.setter
    def audio_encoder(self, value: object | None) -> None:
        self.audio_conditioner._encoder = value

    @property
    def audio_processor(self) -> object | None:
        return self.audio_conditioner._processor

    @audio_processor.setter
    def audio_processor(self, value: object | None) -> None:
        self.audio_conditioner._processor = value

    @staticmethod
    def _resolve_model_dir(model_dir: str) -> Path:
        """Inheritance wrapper around :func:`utils._orchestration.resolve_model_dir`."""
        from ltx_pipelines_mlx.utils._orchestration import resolve_model_dir as _impl

        return _impl(model_dir)

    @staticmethod
    def _fuse_pending_loras(
        transformer_weights: dict[str, mx.array],
        lora_paths: list[tuple[str, float]],
    ) -> dict[str, mx.array]:
        """Inheritance wrapper around :func:`utils._orchestration.fuse_pending_loras`."""
        from ltx_pipelines_mlx.utils._orchestration import fuse_pending_loras as _impl

        return _impl(transformer_weights, lora_paths)

    # ------------------------------------------------------------------
    # Shared component loading methods (used by subclass pipelines)
    # ------------------------------------------------------------------

    def _check_teacache_supported(self, enable_teacache: bool) -> None:
        """Raise ValueError if TeaCache is requested on an LTX-2.5 pack.

        TeaCache coefficients are calibrated for LTX-2.3 only and do not
        transfer to 2.5 packs, which use different sampler dynamics (ancestral
        vs deterministic Euler, different per-step input/output correlations).

        Args:
            enable_teacache: Whether TeaCache was requested.

        Raises:
            ValueError: When both enable_teacache is True and the pack is LTX-2.5.
        """
        if enable_teacache and self._is_25:
            raise ValueError(
                "TeaCache is calibrated for LTX-2.3 only; its polynomial does not "
                "transfer to 2.5 packs. Drop --enable-teacache for this model."
            )

    def _require_generated_keyframes_support(self, generated_keyframes: int | Sequence[int]) -> None:
        """Refuse generated keyframe slots on a checkpoint without the keyframe embedding.

        Call at the top of a ``generate_*`` method, before prompt encoding: the
        answer comes from the checkpoint config alone. Slots on a checkpoint
        without ``use_keyframes_abs_pos_embedding`` would be denoised as
        unmarked tokens while still costing a full latent frame of tokens each,
        so refuse rather than silently degrade (mirror of upstream
        ``DiffusionStage.assert_generated_keyframes_supported``).

        Raises:
            ValueError: If slots are requested and the pack's transformer config
                does not set ``use_keyframes_abs_pos_embedding``.
        """
        if not has_generated_keyframes(generated_keyframes):
            return
        config = LTXModelConfig.from_checkpoint_dir(self.model_dir)
        if config.use_keyframes_abs_pos_embedding:
            return
        raise ValueError(
            f"Generated keyframe slots were requested, but the checkpoint at {self.model_dir} does not set "
            "'use_keyframes_abs_pos_embedding' in its transformer config, so it has no keyframe "
            "absolute-position embedding (LTX 2.5 packs do). Use a 2.5 pack or drop --num-generated-keyframes."
        )

    def _require_num_frames_source(self, num_frames: int | AutoDuration) -> None:
        """Guard against ``AutoDuration`` on a checkpoint with no DurationHead weights.

        Call at the very top of a ``generate_*`` method -- before prompt encoding
        or any other work -- so a pack without DurationHead weights (anything
        predating 2.5) fails fast instead of after paying for discarded work.

        Raises:
            ValueError: If ``num_frames`` is ``AutoDuration`` but this pipeline
                has no duration predictor.
        """
        require_num_frames_source(num_frames, self._duration_predictor)

    def _resolve_num_frames(
        self,
        num_frames: int | AutoDuration,
        *,
        video_encoding: mx.array | None,
        audio_encoding: mx.array | None,
        frame_rate: float,
    ) -> int:
        """Resolve ``num_frames`` to a concrete frame count, predicting it if ``AutoDuration``.

        Call right after prompt encoding (once ``video_encoding``/``audio_encoding``
        exist) and before any shape/position computation that consumes ``num_frames``.
        Prints a ``[auto-duration]`` phase-style line to stderr when a prediction
        actually ran, for observability.

        Returns:
            Concrete frame count on the causal grid: an explicit count is floored to it
            (with a warning), a predicted one already lands on it.
        """
        resolved = snap_num_frames(
            resolve_num_frames(
                num_frames,
                self._duration_predictor,
                video_encoding=video_encoding,
                audio_encoding=audio_encoding,
                frame_rate=frame_rate,
            )
        )
        if isinstance(num_frames, AutoDuration) and self.verbose:
            print(
                f"[auto-duration] predicted {resolved} frames ({resolved / frame_rate:.2f}s @ {frame_rate:.2f} fps)",
                file=sys.stderr,
                flush=True,
            )
        return resolved

    def _load_text_encoder(self) -> None:
        """Load Gemma + connector via the :class:`PromptEncoder` block."""
        with phase("Loading text encoder (Gemma)", verbose=self.verbose):
            self.prompt_encoder.load()

    def _encode_text_with_negative(
        self, prompt: str, negative_prompt: str | None = None
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Load text encoder, encode prompt + negative prompt, materialize, free encoder.

        ``negative_prompt=None`` encodes :data:`DEFAULT_NEGATIVE_PROMPT` (the
        upstream CLI default). Any string — including ``""`` — is encoded
        verbatim, matching upstream, where the pipelines encode whatever
        ``negative_prompt`` they receive. The negative is always a single
        global prompt: Prompt Relay only affects the positive side.

        The two encode calls are materialized **separately** (intermediate
        materialize between positive and negative) so they don't merge into
        a single lazy graph that would queue 2x the Gemma + connector
        forwards into one Metal command buffer — under sustained system
        contention, that combined buffer exceeds the macOS GPU watchdog
        on <=48 GB Macs at HQ shapes (e.g. 1280x704x97).

        Returns:
            Tuple of (video_embeds, audio_embeds, neg_video_embeds, neg_audio_embeds).
        """
        negative = DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        (video_embeds, audio_embeds), (neg_video_embeds, neg_audio_embeds) = self._encode_prompts(prompt, negative)
        return video_embeds, audio_embeds, neg_video_embeds, neg_audio_embeds

    def _encode_prompts(self, *prompts: str) -> list[tuple[mx.array, mx.array]]:
        """Load the text encoder, encode each prompt, materialize it, free the encoder.

        Each prompt is materialized on its own (see :meth:`_encode_text_with_negative`). The
        distilled paths that encode the prompt alone call it with one prompt.

        Returns:
            One ``(video_embeds, audio_embeds)`` pair per prompt, in order.
        """
        _materialize = getattr(mx, "eval")  # noqa: B009 -- security hook flags mx.eval pattern

        self._load_text_encoder()

        encoded = []
        with phase("Encoding prompt", verbose=self.verbose):
            for text in prompts:
                video_embeds, audio_embeds = self._encode_text(text)
                _materialize(video_embeds, audio_embeds)
                encoded.append((video_embeds, audio_embeds))

        # Free text encoder before loading heavy components
        self.text_encoder = None
        self.feature_extractor = None
        aggressive_cleanup()

        return encoded

    def _load_vae_encoder(self) -> None:
        """Load VAE encoder via the :class:`ImageConditioner` block."""
        self.image_conditioner.load()

    def _load_audio_encoder(self) -> None:
        """Load audio VAE encoder + processor via the AudioConditioner block."""
        self.audio_conditioner.load()

    def _load_decoders(self) -> None:
        """Load VAE decoder + audio decoder + vocoder via composition blocks.

        The audio block stays unloaded when ``generate_audio`` is ``False``.
        """
        self.video_decoder_block.video_decoder = self.video_decoder
        self.video_decoder_block.diffvae_tile = self.diffvae_tile
        diffusion_suffix = " diffusion" if self.video_decoder == "diffusion" else ""
        if not self.generate_audio:
            with phase(f"Loading decoders (VAE{diffusion_suffix} only, --no-audio)", verbose=self.verbose):
                self.video_decoder_block.load()
            return
        with phase(f"Loading decoders (VAE{diffusion_suffix} + audio + vocoder)", verbose=self.verbose):
            self.video_decoder_block.load()
            self.audio_decoder_block.load()

    def _load_dev_transformer(self) -> LTXModel:
        """Load the dev (non-distilled) transformer; honors ``_pending_loras``."""
        assert self._dev_transformer is not None, "_dev_transformer must be set before calling _load_dev_transformer()"
        dev_path = self.model_dir / self._dev_transformer
        if not dev_path.exists():
            raise FileNotFoundError(
                f"Dev transformer not found: {dev_path}\n"
                "This pipeline requires the dev model for CFG guidance.\n"
                "Use: --model dgrauet/ltx-2.3-mlx-q8"
            )
        return self._load_transformer_with_optional_streaming(dev_path)

    @staticmethod
    def _resolve_safetensors(model_dir: Path, stem: str) -> Path:
        """Return the path for a (possibly versioned) safetensors file.

        Prefers explicitly versioned files (``{stem}-*.safetensors``, e.g.
        ``transformer-distilled-1.1.safetensors``) over the unversioned exact
        name, taking the alphabetically latest when multiple versions exist.
        Falls back to ``{stem}.safetensors`` when no versioned file is found,
        and returns the canonical exact path when nothing exists so callers
        surface a clear FileNotFoundError.

        Note: selection is lexicographic, not semantic. This is correct for the
        current single-digit minor scheme (``1.0`` < ``1.1``) but would order
        ``-1.10`` *below* ``-1.9``. Revisit with a numeric version key if LTX
        ever ships double-digit minors.
        """
        versioned = sorted(model_dir.glob(f"{stem}-*.safetensors"))
        if versioned:
            return versioned[-1]
        return model_dir / f"{stem}.safetensors"

    def _resolve_upsampler_path(self) -> Path:
        """Return the spatial-upscaler weights file to load for stage 2.

        LTX-2.5 packs ship ``spatial_upscaler_x2_v1_0.safetensors``; the 2.3
        packs ship ``spatial_upscaler_x2_v1_1.safetensors`` (or the older
        ``ltx-2.3-spatial-upscaler-x2`` name). The 2.5 name is only consulted
        on 2.5 packs, so the 2.3 resolution order is untouched.

        Raises:
            FileNotFoundError: when no upsampler weights file is present in the
                model dir. Stage 2 upscales the latent through this module
                unconditionally; with a randomly-initialised ``LatentUpsampler``
                the output decodes into a periodic pixel-shuffle grid ("mosaic")
                with no other error. A missing file must therefore fail loud
                rather than silently degrade.
        """
        stems = ["ltx-2.3-spatial-upscaler-x2", "spatial_upscaler_x2_v1_1"]
        if self._is_25:
            stems.insert(0, "spatial_upscaler_x2_v1_0")

        # First existing file in ``stems`` order; the v1_1 name is only the path reported when none exists.
        weights_path = self.model_dir / "spatial_upscaler_x2_v1_1.safetensors"
        for stem in stems:
            resolved = self._resolve_safetensors(self.model_dir, stem)
            if resolved.exists():
                weights_path = resolved
                break

        if not weights_path.exists():
            expected = "spatial_upscaler_x2_v1_0.safetensors" if self._is_25 else "spatial_upscaler_x2_v1_1.safetensors"
            repo = "dgrauet/ltx-2.5-mlx-q8" if self._is_25 else "dgrauet/ltx-2.3-mlx-q8"
            raise FileNotFoundError(
                f"Spatial upsampler weights not found in {self.model_dir} "
                f"(looked for {', '.join(f'{s}*.safetensors' for s in stems)}). "
                "Stage-2 upscaling requires it; without "
                "it the latent is upscaled by an untrained module and the "
                "output degrades into a periodic 'mosaic' grid. Download it, "
                f"e.g.: hf download {repo} "
                f"{expected} --local-dir {self.model_dir}"
            )
        return weights_path

    def _build_upsampler(self, weights_path: Path) -> LatentUpsampler:
        """Build a :class:`LatentUpsampler` from ``<stem>_config.json`` and load ``weights_path``."""
        import json

        config_path = weights_path.parent / f"{weights_path.stem}_config.json"
        if config_path.exists():
            raw_config = json.loads(config_path.read_text())
            # Old format nests fields under a "config" key; newer conversions
            # (e.g. LTX-2.5) emit the fields flat at the top level.
            config = raw_config.get("config", raw_config)
            upsampler = LatentUpsampler.from_config(config)
        else:
            upsampler = LatentUpsampler()

        raw = load_split_safetensors(weights_path)
        # Old format keys are prefixed with the stem; new format uses bare keys.
        stem_prefix = weights_path.stem + "."
        if raw and all(k.startswith(stem_prefix) for k in raw):
            raw = {k[len(stem_prefix) :]: v for k, v in raw.items()}
        upsampler.load_weights(list(raw.items()))
        return upsampler

    def _load_upsampler(self) -> None:
        """Load the spatial upsampler from config and weights.

        Raises:
            FileNotFoundError: propagated from :meth:`_resolve_upsampler_path`
                when no upsampler weights file is present in the model dir.
        """
        self.upsampler = self._build_upsampler(self._resolve_upsampler_path())
        aggressive_cleanup()

    @classmethod
    def _resolve_distilled_transformer(cls, model_dir: Path) -> Path:
        """Return the distilled transformer checkpoint of a pack.

        ``transformer.safetensors`` when the pack ships a single transformer, else the
        (possibly versioned) ``transformer-distilled*.safetensors`` via :meth:`_resolve_safetensors`.
        """
        single = model_dir / "transformer.safetensors"
        return single if single.exists() else cls._resolve_safetensors(model_dir, "transformer-distilled")

    def _load_transformer_with_optional_streaming(self, transformer_path: Path) -> LTXModel:
        """Load a transformer from ``transformer_path``; honors ``_pending_loras``.

        The single entry point for DiT construction across every pipeline's
        ``load()``. Routes through :func:`utils._orchestration.load_transformer`
        when no LoRAs are pending, or fuses LoRA deltas into the weight dict
        before quantization when ``self._pending_loras`` is set by the CLI.
        When a LoRA targets a layer below 8 bits, or with
        ``LTX2_LORA_MODE=unfused``, it loads the model as is and attaches the
        LoRAs as run-time adapters instead (see
        :func:`ltx_core_mlx.loader.resolve_lora_mode` and
        :func:`ltx_core_mlx.loader.attach_loras`).

        In ``low_ram_streaming`` mode, LoRAs are attached as
        :class:`BlockLoraSource` objects on the :class:`StreamingLTXModel`
        wrapper — each bind fuses the block's deltas, or loads them as adapter
        factors when unfused, rather than materialising the full weight dict.
        This mirrors
        :meth:`ICLoraPipeline._fuse_loras`'s streaming branch.
        """
        pending_loras = getattr(self, "_pending_loras", None)
        with phase(f"Loading transformer ({transformer_path.name})", verbose=self.verbose):
            if not pending_loras:
                from ltx_pipelines_mlx.utils._orchestration import load_transformer as _impl

                return apply_compute_dtype_from_env(_impl(transformer_path, low_ram_streaming=self.low_ram_streaming))

            if self.low_ram_streaming:
                from ltx_core_mlx.loader.block_streaming import BlockLoraSource
                from ltx_core_mlx.loader.sd_ops import (
                    LTXV_LORA_BLOCK_PREFIX,
                    LTXV_LORA_COMFY_RENAMING_MAP,
                )
                from ltx_pipelines_mlx.utils._orchestration import load_transformer as _load_impl
                from ltx_pipelines_mlx.utils._orchestration import resolve_lora_path

                model = _load_impl(transformer_path, low_ram_streaming=True)
                sources: list = list(object.__getattribute__(model, "_lora_sources"))
                resolved_loras = [(resolve_lora_path(path), strength) for path, strength in pending_loras]
                lora_mode = resolve_lora_mode(self.lora_mode, [path for path, _ in resolved_loras], model)
                for lora_path, strength in resolved_loras:
                    sources.append(
                        BlockLoraSource(
                            lora_path,
                            block_prefix=LTXV_LORA_BLOCK_PREFIX,
                            strength=strength,
                            sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
                            fuse=streamed_lora_fuse(lora_mode),
                        )
                    )
                object.__setattr__(model, "_lora_sources", sources)
                return apply_compute_dtype_from_env(model)

            transformer_weights: dict[str, mx.array] | None = None
            if self.lora_mode == LORA_MODE_AUTO:
                from ltx_pipelines_mlx.utils._orchestration import resolve_lora_path

                pending_loras = [(resolve_lora_path(path), strength) for path, strength in pending_loras]
                # Memory-mapped and lazy: the mode is read from shapes, before any weight is loaded.
                transformer_weights = load_split_safetensors(transformer_path, prefix="transformer.")
            lora_mode = resolve_lora_mode(self.lora_mode, [path for path, _ in pending_loras], transformer_weights)

            if unfused_loras_requested(lora_mode, self.low_ram_streaming):
                del transformer_weights
                from ltx_pipelines_mlx.utils._orchestration import attach_pending_loras
                from ltx_pipelines_mlx.utils._orchestration import load_transformer as _load_impl

                dit = _load_impl(transformer_path, low_ram_streaming=False)
                # Nothing detaches user LoRAs, so the handle is dropped (a reload starts clean).
                attach_pending_loras(dit, pending_loras)
                return apply_compute_dtype_from_env(dit)

            if transformer_weights is None:
                transformer_weights = load_split_safetensors(transformer_path, prefix="transformer.")
            transformer_weights = self._fuse_pending_loras(transformer_weights, pending_loras)
            config = LTXModelConfig.from_checkpoint_dir(transformer_path.parent)
            validate_config_matches_weights(transformer_path, config)
            dit = LTXModel(config)
            apply_quantization(dit, transformer_weights)
            dit.load_weights(list(transformer_weights.items()))
            # Force materialisation so the phase marker reports actual load
            # work (MLX is lazy — load_weights builds a graph only). Mirrors
            # the same guard in utils._orchestration.load_transformer.
            _materialize = getattr(mx, "eval")  # noqa: B009 -- mx.eval is the MLX graph materialiser
            _materialize(dit.parameters())
            aggressive_cleanup()
            return apply_compute_dtype_from_env(dit)

    def _drop_dit_with_run_loras(self) -> None:
        """Free a transformer that still holds the stage-2 LoRA of a previous run; stage 1 then loads a clean one.

        Called before the prompt is encoded, so that the stale transformer does not sit beside the text encoder.
        """
        if has_run_loras(self.dit):
            self.dit = None
            self._loaded = False
            aggressive_cleanup()

    def _recast_after_inplace_fusion(self, dit: LTXModel | None = None) -> None:
        """Re-apply the DiT's compute dtype after weights were fused in place.

        LoRA fusion re-quantizes from a float32 weight, but since #186
        (``fuse_loras._fuse_delta_with_quantized``) the fused scales/biases, like
        fused float weights, keep their pre-fusion dtype, so with a compute dtype
        set they are already in it. The recast is kept as a cheap safety net: a
        fusion path that ever returned float32 scales would otherwise silently
        run every fused layer's ``quantized_matmul`` in float32.

        Args:
            dit: The transformer that was fused (defaults to ``self.dit``).
        """
        dit = self.dit if dit is None else dit
        dtype = getattr(dit, "compute_dtype", None)
        if dit is not None and dtype is not None:
            dit.set_compute_dtype(dtype)

    def _stepwise_hook(
        self,
        latent_frames: int,
        latent_height: int,
        latent_width: int,
        *,
        stage: int | None = None,
    ) -> OnStepFn | None:
        """Return the ``on_step`` callable for a denoising loop, or None.

        Binds this loop's latent geometry to the shared stepwise handler so the
        samplers stay ignorant of pipelines, decoders and patchifiers. Pass
        ``stage`` in multi-stage pipelines to keep each stage's previews (which
        run at different resolutions) in separate files.

        Note that previews force the VAE decoder to stay resident through
        denoising, which the pipelines otherwise avoid — see ``utils.stepwise``.
        """
        if self.stepwise is None:
            return None
        return self.stepwise.bind(
            latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            decoder_block=self.video_decoder_block,
            patchifier=self.video_patchifier,
            stage=stage,
        )

    def _decode_and_save_video(
        self,
        video_latent: mx.array,
        audio_latent: mx.array,
        output_path: str,
        *,
        frame_rate: float,
        seed: int = 0,
        keyframes: DecodeKeyframes | None = None,
    ) -> str:
        """Inheritance wrapper around :func:`utils._orchestration.decode_and_save_video`."""
        from ltx_pipelines_mlx.utils._orchestration import decode_and_save_video as _impl

        if self.low_memory and self.dit is not None:
            # The latents are materialized: the DiT is no longer needed. In the
            # two-stage strength-1.0 swap path it is a fully-loaded (non-streamed)
            # ~8 GB q8 transformer; keeping it across the ~13 GB-peak VAE decode
            # pushes a 32 GB Mac past the jetsam limit (observed: SIGKILL with
            # active=7.8 GB at decode entry). load() reloads it on demand.
            self.dit = None
            self._loaded = False
            aggressive_cleanup()

        label = "Decoding video + audio + muxing" if self.generate_audio else "Decoding video (--no-audio)"
        with phase(label, verbose=self.verbose):
            return _impl(
                self.video_decoder_block,
                self.audio_decoder_block,
                video_latent,
                audio_latent,
                output_path,
                frame_rate=frame_rate,
                low_memory=self.low_memory,
                generate_audio=self.generate_audio,
                seed=seed,
                keyframes=keyframes,
            )

    # ------------------------------------------------------------------
    # Original one-stage pipeline methods
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load DiT + VAE + decoders from disk.

        Subclasses' ``generate_*`` methods own the text encoder
        lifecycle: they encode the prompt and free Gemma before
        calling :meth:`load`, so this method intentionally does NOT
        reload Gemma. Doing so would thrash the Metal heap (7.5 GB
        load/mmap + free) right before the 10 GB DiT — a documented
        cause of macOS GPU watchdog crashes under sustained system
        contention.
        """
        if self._loaded:
            return

        model_dir = self.model_dir

        # Stage 1: DiT (largest component); LoRA fusion happens inside the wrapper.
        if self.dit is None:
            self.dit = self._load_transformer_with_optional_streaming(self._resolve_distilled_transformer(model_dir))

        # Stage 2: VAE + audio (smaller components)
        self._load_decoders()

        self._loaded = True

    def _encode_nag(self, negative_prompt: str, config: NAGConfig) -> NAGGuidance:
        """Encode the NAG negative prompt and bind it to ``config`` (text encoder already loaded).

        Materialized on its own, after the positive prompt, for the same watchdog reason as
        :meth:`_encode_text_with_negative`. One encode per run: every step and both stages
        reuse the result.
        """
        _materialize = getattr(mx, "eval")  # noqa: B009 -- mx.eval is the MLX graph materialiser
        with phase("Encoding NAG negative prompt", verbose=self.verbose):
            neg_video_embeds, neg_audio_embeds = self._encode_text(negative_prompt)
            _materialize(neg_video_embeds, neg_audio_embeds)
        return NAGGuidance.from_config(config, neg_video_embeds, neg_audio_embeds)

    def _encode_text(self, prompt: str) -> tuple[mx.array, mx.array]:
        """Encode prompt to (video, audio) embeddings via the PromptEncoder block.

        Inheritance-API thin wrapper. New code should prefer
        ``self.prompt_encoder(prompt)`` directly (composition style).
        """
        return self.prompt_encoder.encode(prompt)

    # ------------------------------------------------------------------
    # Prompt Relay (temporal cross-attention prompt gating)
    # ------------------------------------------------------------------

    def _prompt_relay_setup(
        self, prompt: str, prompt_relay: PromptRelayInput | None
    ) -> tuple[str, list[tuple[int, int]] | None]:
        """Resolve the prompt actually encoded + per-segment token ranges.

        With Prompt Relay active, the encoded (positive) prompt is the global
        prompt followed by the space-joined local prompts; the returned token
        ranges index those locals for :meth:`_prompt_relay_mask_builder`. Returns
        ``(prompt, None)`` when Prompt Relay is off.
        """
        if prompt_relay is None:
            return prompt, None
        if getattr(self, "_tile_count", None) is not None:
            raise ValueError(
                "Prompt Relay is not compatible with modality tiling "
                "(--tile-frames / --tile-spatial). Run without tiling."
            )
        from ltx_core_mlx.conditioning.prompt_relay import map_token_ranges

        self._load_text_encoder()
        tokenizer = self.text_encoder._tokenizer
        max_length = int(os.environ.get("LTX2_GEMMA_MAX_LENGTH", "1024"))
        return map_token_ranges(tokenizer, prompt, prompt_relay.local_prompts, max_length=max_length)

    @staticmethod
    def _prompt_relay_mask_builder(
        prompt_relay: PromptRelayInput | None,
        token_ranges: list[tuple[int, int]] | None,
        num_text_tokens: int,
    ) -> Callable[[int, int, int, int], mx.array | None]:
        """Return a per-stage builder for the additive video->text cross-attn bias.

        The returned closure takes only the stage-varying dims
        ``(latent_f, latent_h, latent_w, num_video_tokens)`` — a single call site
        can't silently mis-order the fixed args — and rebuilds the mask each stage
        because tokens-per-frame (``latent_h * latent_w``) differs between half- and
        full-resolution stages. The closure returns ``None`` when Prompt Relay is
        off (``token_ranges is None``).
        """
        if token_ranges is None:
            return lambda latent_f, latent_h, latent_w, num_video_tokens: None
        from ltx_core_mlx.conditioning.prompt_relay import (
            build_relay_mask,
            distribute_segment_lengths,
        )

        def _build(latent_f: int, latent_h: int, latent_w: int, num_video_tokens: int) -> mx.array:
            seg_lengths = distribute_segment_lengths(
                len(prompt_relay.local_prompts), latent_f, prompt_relay.segment_lengths
            )
            return build_relay_mask(
                token_ranges=token_ranges,
                segment_lengths=seg_lengths,
                num_video_tokens=num_video_tokens,
                tokens_per_frame=latent_h * latent_w,
                latent_frames=latent_f,
                num_text_tokens=num_text_tokens,
                epsilon=prompt_relay.epsilon,
                strength=prompt_relay.strength,
            )

        return _build

    @staticmethod
    def _prompt_relay_audio_mask_builder(
        prompt_relay: PromptRelayInput | None,
        token_ranges: list[tuple[int, int]] | None,
        num_text_tokens: int,
        default_audio_strength: float,
    ) -> Callable[[int, LatentState | None], mx.array | None]:
        """Return a per-stage builder for the additive audio->text cross-attn bias (``audio_attn2``).

        The closure takes ``(latent_f, audio_state)`` and is called once per stage: the
        stage's audio tokens are laid on the video's latent-frame timeline (token *i* at
        ``i * latent_f / num_audio_tokens``), with the same segments as
        :meth:`_prompt_relay_mask_builder`. It returns ``None`` (and builds nothing) when
        Prompt Relay is off, when the audio strength is 0 (a video-only relay then passes
        exactly what it passed before the audio mask existed), and for an absent or frozen
        audio stream, which is conditioning and is not generated.

        ``default_audio_strength`` applies when ``prompt_relay.audio_strength`` is ``None``:
        the distilled paths pass ``1.0``; the dev + CFG paths pass ``0.0``. On the CFG
        two-stage path the audio mask did not move the speech into its segments (2.5 q8,
        384x640x97, segments 6/7: one seed unchanged, another lost its first line, with
        STG, the isolated-modality pass, audio CFG or the rescale changed one at a time),
        so it is opt-in there.
        """
        audio_strength = (
            default_audio_strength
            if prompt_relay is None or prompt_relay.audio_strength is None
            else prompt_relay.audio_strength
        )
        if token_ranges is None or audio_strength == 0.0:
            return lambda latent_f, audio_state: None
        from ltx_core_mlx.conditioning.prompt_relay import (
            build_relay_mask_audio,
            distribute_segment_lengths,
        )

        epsilon = prompt_relay.epsilon if prompt_relay.audio_epsilon is None else prompt_relay.audio_epsilon

        def _build(latent_f: int, audio_state: LatentState | None) -> mx.array | None:
            if audio_state is None or audio_state.frozen:
                return None
            seg_lengths = distribute_segment_lengths(
                len(prompt_relay.local_prompts), latent_f, prompt_relay.segment_lengths
            )
            return build_relay_mask_audio(
                token_ranges=token_ranges,
                segment_lengths=seg_lengths,
                num_audio_tokens=audio_state.latent.shape[1],
                latent_frames=latent_f,
                num_text_tokens=num_text_tokens,
                epsilon=epsilon,
                strength=audio_strength,
            )

        return _build

    @staticmethod
    def _pre_denoise_flush(video_state: LatentState, audio_state: LatentState) -> None:
        """Force-materialise noised states before starting the denoise loop.

        Flushing here prevents the macOS Metal GPU watchdog from firing
        (``MTLCommandBufferErrorInternal`` code 14) when a large lazy graph
        — VAE encoding, conditioning blend, or noise addition — accumulates
        and is submitted as a single oversized command buffer.  Completing
        the graph in its own buffer before the denoise loop starts keeps each
        subsequent Metal command buffer within the watchdog window.

        Applies to all Apple Silicon Macs: the bug has been observed on
        M2 Max 64 GB and is not specific to the <=48 GB tier.
        """
        # NOTE: mx.eval is MLX graph evaluation, NOT Python eval()
        mx.eval(video_state.latent, video_state.clean_latent, audio_state.latent)

    @staticmethod
    def _save_waveform(waveform: mx.array, path: str, sample_rate: int = 48000) -> None:
        """Inheritance wrapper around :func:`utils._orchestration.save_waveform`."""
        from ltx_pipelines_mlx.utils._orchestration import save_waveform as _impl

        _impl(waveform, path, sample_rate=sample_rate)
