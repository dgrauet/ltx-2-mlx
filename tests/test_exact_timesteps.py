"""The DiT gets the scheduler's exact timestep.

bfloat16 keeps 8 significant bits: rounded to it, the distilled sigma 0.99375 becomes 0.9921875, and the timestep
993.75 becomes 992. Upstream keeps the sigmas, the denoise mask and the sinusoidal embedding in float32.
"""

import mlx.core as mx
import pytest

from ltx_core_mlx.components.diffusion_steps import EulerAncestralDiffusionStep
from ltx_core_mlx.components.guiders import MultiModalGuiderParams, create_multimodal_guider_factory
from ltx_core_mlx.conditioning.types.latent_cond import LatentState
from ltx_core_mlx.model.transformer.adaln import AdaLayerNormSingle
from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
from ltx_core_mlx.model.transformer.timestep_embedding import get_timestep_embedding
from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, STAGE_2_SIGMAS, sigma_to_timestep
from ltx_pipelines_mlx.utils.samplers import (
    denoise_loop,
    euler_ancestral_denoising_loop,
    guided_denoise_loop,
    res2s_denoise_loop,
)

SIGMA = 0.99375
NV, NA, NT, C = 8, 4, 4, 8


def _model() -> LTXModel:
    mx.random.seed(11)
    return LTXModel(
        LTXModelConfig(
            num_layers=1,
            video_dim=32,
            audio_dim=16,
            video_num_heads=4,
            audio_num_heads=4,
            video_head_dim=8,
            audio_head_dim=4,
            av_cross_num_heads=4,
            av_cross_head_dim=4,
            video_patch_channels=C,
            audio_patch_channels=C,
            ff_mult=2.0,
            timestep_embedding_dim=32,
            av_ca_timestep_scale_multiplier=1000,
        )
    )


@pytest.fixture
def adaln_inputs(monkeypatch) -> list[mx.array]:
    """Every timestep embedding an AdaLN module receives."""
    seen: list[mx.array] = []
    original = AdaLayerNormSingle.__call__

    def spy(self, t_emb, *args, **kwargs):
        seen.append(t_emb)
        return original(self, t_emb, *args, **kwargs)

    monkeypatch.setattr(AdaLayerNormSingle, "__call__", spy)
    return seen


def _latents() -> dict:
    mx.random.seed(3)
    return {
        "video_latent": mx.random.normal((1, NV, C)).astype(mx.bfloat16),
        "audio_latent": mx.random.normal((1, NA, C)).astype(mx.bfloat16),
    }


def _assert_all_embed(seen: list[mx.array], timestep: float) -> None:
    expected = get_timestep_embedding(mx.array([timestep], dtype=mx.float32), 32)
    assert seen
    for emb in seen:
        rows = emb.reshape(-1, 32)
        assert mx.allclose(rows, mx.broadcast_to(expected, rows.shape), atol=1e-4).item()


def test_forward_embeds_the_exact_timestep(adaln_inputs):
    _model()(**_latents(), timestep=mx.array([SIGMA]))
    _assert_all_embed(adaln_inputs, 993.75)


def test_modality_sigmas_embed_the_exact_timestep(adaln_inputs):
    sigma = mx.array([SIGMA])
    _model()(**_latents(), timestep=sigma, video_sigma=sigma, audio_sigma=sigma)
    _assert_all_embed(adaln_inputs, 993.75)


def test_gate_signal_embeds_the_exact_timestep(adaln_inputs):
    _model().compute_gate_signal(**_latents(), timestep=mx.array([SIGMA]))
    _assert_all_embed(adaln_inputs, 993.75)


class _Recorder:
    """X0 stub that records the timesteps of each call."""

    def __init__(self):
        self.sigmas: list[mx.array] = []
        self.video_timesteps: list[mx.array] = []
        self.gate_timesteps: list[mx.array] = []
        self.model = self  # the samplers reach the gate signal through ``X0Model.model``

    def compute_gate_signal(self, *, video_latent, timestep, **_):
        self.gate_timesteps.append(timestep)
        return video_latent

    def __call__(self, *, video_latent, audio_latent, sigma, video_timesteps=None, **_):
        self.sigmas.append(sigma)
        if video_timesteps is not None:
            self.video_timesteps.append(video_timesteps)
        return video_latent * 0.5, audio_latent * 0.5


def _states(preserved: int) -> tuple[LatentState, LatentState]:
    latents = _latents()
    mask = (mx.arange(NV) >= preserved).astype(mx.bfloat16).reshape(1, NV, 1)
    video = LatentState(latents["video_latent"], mx.zeros((1, NV, C), dtype=mx.bfloat16), mask)
    audio = LatentState(
        latents["audio_latent"], mx.zeros((1, NA, C), dtype=mx.bfloat16), mx.ones((1, NA, 1), dtype=mx.bfloat16)
    )
    return video, audio


def _run(loop: str, model: _Recorder, states: tuple[LatentState, LatentState], **extra) -> None:
    text = mx.zeros((1, NT, C))
    kwargs = {"sigmas": DISTILLED_SIGMAS, "show_progress": False, **extra}
    if loop == "ancestral":
        euler_ancestral_denoising_loop(
            DISTILLED_SIGMAS,
            *states,
            EulerAncestralDiffusionStep(eta=1.0, s_noise=1.0),
            model,
            text,
            text,
            noise_seed=0,
            show_progress=False,
        )
    elif loop == "guided":
        factory = create_multimodal_guider_factory(MultiModalGuiderParams())
        guided_denoise_loop(model, *states, text, text, factory, factory, **kwargs)
    else:
        {"euler": denoise_loop, "res2s": res2s_denoise_loop}[loop](model, *states, text, text, **kwargs)


@pytest.mark.parametrize("loop", ["euler", "ancestral", "guided", "res2s"])
def test_samplers_pass_the_exact_sigma(loop):
    model = _Recorder()
    _run(loop, model, _states(preserved=2))
    seen = [s.astype(mx.float32).item() for s in model.sigmas]
    for sigma in DISTILLED_SIGMAS[:-1]:
        assert min(abs(s - sigma) for s in seen) < 1e-6, sigma
    # Per-token timesteps: zero on the preserved tokens, the same exact sigma elsewhere.
    assert len(model.video_timesteps) == len(seen)
    for sigma, tokens in zip(seen, model.video_timesteps, strict=True):
        assert tokens[0, :2].tolist() == [0.0, 0.0]
        assert tokens[0, 2:].tolist() == pytest.approx([sigma] * (NV - 2), abs=1e-6)


@pytest.mark.parametrize("loop", ["guided", "res2s"])
def test_teacache_gate_gets_the_exact_sigma(loop):
    model = _Recorder()
    _run(loop, model, _states(preserved=0), tap=lambda *_: None)
    assert [t.item() for t in model.gate_timesteps] == pytest.approx(DISTILLED_SIGMAS[:-1], abs=1e-6)


@pytest.mark.parametrize("sigma", [*DISTILLED_SIGMAS, *STAGE_2_SIGMAS])
def test_sigma_to_timestep_is_exact(sigma):
    assert sigma_to_timestep(sigma).item() == pytest.approx(sigma, abs=1e-6)
