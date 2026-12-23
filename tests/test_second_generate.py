"""A second ``generate`` on the same pipeline gives what the first one gave.

The transformer stays resident between two calls. A LoRA applied by the first one must not be
applied again on top (ic-lora, lipdub), nor leak into the next stage 1 when it belongs to stage 2
only (two-stage, two-stage HQ, a2v, DFR), and the components freed by ``low_memory`` must come back.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

import ltx_pipelines_mlx.distilled as distilled_mod
from ltx_core_mlx.loader.block_streaming import StreamingLTXModel
from ltx_core_mlx.model.transformer.model import LTXModelConfig
from ltx_pipelines_mlx.dfr import DFRPipeline
from ltx_pipelines_mlx.ic_lora import ICLoraPipeline
from ltx_pipelines_mlx.utils import _orchestration
from ltx_pipelines_mlx.utils.samplers import DenoiseOutput
from tests.test_compute_dtype import _config
from tests.test_lora_mode_default import _BLOCK_0, _BLOCK_1, _lora, _pack, _pipe, _uniform

_RAM = pytest.mark.parametrize("low_ram", [False, True], ids=["resident", "low-ram"])
_REAL_CONFIG_READER = LTXModelConfig.__dict__["from_checkpoint_dir"]
_BITS = pytest.mark.parametrize("bits", [4, 8])  # unfused and fused by default


@pytest.fixture(autouse=True)
def _env_and_config(monkeypatch):
    monkeypatch.delenv("LTX2_LORA_MODE", raising=False)
    monkeypatch.delenv("LTX2_COMPUTE_DTYPE", raising=False)
    monkeypatch.setattr(LTXModelConfig, "from_checkpoint_dir", classmethod(lambda cls, _dir: _config()))


def _snapshot(dit) -> tuple[list[tuple[str, float]], dict[str, mx.array]]:
    """What a forward would run on: the streamed LoRA sources and the resident arrays."""
    arrays = dict(tree_flatten(dit.parameters()))
    if not isinstance(dit, StreamingLTXModel):
        return [], arrays
    sources = [(Path(s._lora_path).name, s.strength) for s in object.__getattribute__(dit, "_lora_sources")]
    # The shared block holds nothing meaningful until a forward binds it.
    return sources, {k: v for k, v in arrays.items() if not k.startswith("inner.transformer_blocks.")}


def _same(a, b) -> bool:
    return a[0] == b[0] and a[1].keys() == b[1].keys() and all(mx.array_equal(a[1][k], b[1][k]).item() for k in a[1])


# ---- ic-lora: the LoRA stays on, once -------------------------------------------------------------


@_RAM
@_BITS
@pytest.mark.parametrize("dev_mode", [False, True])
def test_ic_lora_applies_its_loras_once(tmp_path, bits, low_ram, dev_mode):
    pack, task = _pack(tmp_path, _uniform(bits)), _lora(tmp_path, (_BLOCK_0,), "task.safetensors")
    pipe = _pipe("ic-lora", pack, task, low_ram=low_ram)
    if dev_mode:
        pipe.dev_mode = True
        pipe.distilled_lora_path = _lora(tmp_path, (_BLOCK_1,), "distilled.safetensors")
    clean = _snapshot(pipe.dit)
    pipe._fuse_loras()
    first = _snapshot(pipe.dit)
    assert not _same(first, clean)
    pipe._fuse_loras()
    assert _same(_snapshot(pipe.dit), first)


@_RAM
@_BITS
def test_ic_lora_is_applied_again_after_a_clean_stage_2(tmp_path, bits, low_ram):
    pipe = _pipe("ic-lora", _pack(tmp_path, _uniform(bits)), _lora(tmp_path), low_ram=low_ram)
    clean = _snapshot(pipe.dit)
    pipe._fuse_loras()
    first = _snapshot(pipe.dit)
    pipe._reload_clean_transformer()
    assert _same(_snapshot(pipe.dit), clean)
    pipe._fuse_loras()
    assert _same(_snapshot(pipe.dit), first)


def _loadable(pipe, monkeypatch, encoder) -> None:
    """Give ``pipe`` the real ``load()`` on stub components, under ``low_memory``."""
    pipe.low_memory = True
    pipe.dit = None
    pipe.upsampler = None
    pipe._loaded = False
    pipe.image_conditioner._encoder = None
    pipe.load = ICLoraPipeline.load.__get__(pipe)
    pipe._load_transformer_with_optional_streaming = lambda path: SimpleNamespace()
    pipe._load_vae_encoder = lambda: setattr(pipe.image_conditioner, "_encoder", encoder)
    upsample = lambda x: mx.repeat(mx.repeat(x, 2, axis=3), 2, axis=4)  # noqa: E731
    pipe._load_upsampler = lambda: setattr(pipe, "upsampler", upsample)


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"upsample_only": True},
        {"upsample_only": True, "refine_steps": 2},
        {"stage_2_ic_lora": True},
        {"single_stage": True},
        {"skip_stage_2": True},
    ],
    ids=lambda kw: "+".join(kw) or "two_stage",
)
def test_ic_lora_generates_twice_under_low_memory(tmp_path, monkeypatch, kw):
    from ltx_pipelines_mlx import ic_lora as ic_mod
    from tests.test_ic_lora_stage2_model import _Enc
    from tests.test_ic_lora_stage2_model import _pipe as _generating_pipe

    pipe, calls = _generating_pipe(tmp_path, monkeypatch)
    monkeypatch.setattr(ICLoraPipeline, "vae_encoder", property(lambda self: self.image_conditioner._encoder))
    monkeypatch.setattr(ic_mod, "append_ic_lora_reference_video_conditionings", lambda conds, *a, **k: None)
    _loadable(pipe, monkeypatch, _Enc())
    run = dict(height=128, width=128, num_frames=17, frame_rate=24.0, seed=1, **kw)
    first, _ = pipe.generate("a fox", [], **run)
    n = len(calls)
    second, _ = pipe.generate("a fox", [], **run)
    assert len(calls) == 2 * n
    assert mx.array_equal(first, second).item()


def test_lipdub_generates_twice_under_low_memory(tmp_path, monkeypatch):
    from tests.test_frozen_pipeline_streams import _FakeVaeEncoder, _make_lipdub

    pipe, loop = _make_lipdub(tmp_path, monkeypatch)
    _loadable(pipe, monkeypatch, _FakeVaeEncoder())
    run = dict(prompt="lip sync", reference_video_path="unused.mp4", height=64, width=64, seed=7)
    first, *_ = pipe.generate_lipdub(**run)
    second, *_ = pipe.generate_lipdub(**run)
    assert len(loop.calls) == 4
    assert mx.array_equal(first, second).item()


# ---- two-stage family: the distilled LoRA belongs to stage 2 ---------------------------------------


class _DitLog:
    """Denoising-loop stand-in: notes how many distilled LoRAs the model holds at each call."""

    def __init__(self) -> None:
        self.held: list[int] = []

    def __call__(self, **kwargs) -> DenoiseOutput:
        self.held.append(kwargs["model"].distilled_loras)
        return DenoiseOutput(video_latent=kwargs["video_state"].latent, audio_latent=kwargs["audio_state"].latent)


def _count_distilled_loras(pipe, monkeypatch, mod, *loops: str) -> _DitLog:
    """Dev transformers that count the distilled LoRAs applied to them, through the real entry point."""
    for name in ("_fuse_distilled_lora", "load"):
        pipe.__dict__.pop(name, None)  # the harness stubs
    pipe.low_ram_streaming = True  # _fuse_distilled_lora then delegates to the swap, stubbed below
    pipe._swap_to_distilled_streamer = lambda: setattr(pipe.dit, "distilled_loras", pipe.dit.distilled_loras + 1)
    pipe._load_dev_transformer = lambda: SimpleNamespace(distilled_loras=0)
    pipe.dit = None
    log = _DitLog()
    for name in loops:
        monkeypatch.setattr(mod, name, log)
    return log


@pytest.mark.parametrize("hq", [False, True], ids=["two-stage", "hq"])
def test_two_stage_starts_each_run_without_the_distilled_lora(tmp_path, monkeypatch, hq):
    from ltx_pipelines_mlx import ti2vid_two_stages, ti2vid_two_stages_hq
    from tests.test_ltx25_two_stage import _make_two_stage, _make_two_stage_hq, _stub_generate

    make, mod, loops = (
        (_make_two_stage_hq, ti2vid_two_stages_hq, ["res2s_denoise_loop"])
        if hq
        else (_make_two_stage, ti2vid_two_stages, ["guided_denoise_loop", "denoise_loop"])
    )
    pipe = make(tmp_path, monkeypatch, ltx25=False)
    pipe.low_memory = False
    _stub_generate(pipe, monkeypatch, mod, loops[0])
    pipe._load_vae_encoder = lambda: None
    log = _count_distilled_loras(pipe, monkeypatch, mod, *loops)
    for _ in range(2):
        pipe.generate_two_stage(prompt="a fox", height=128, width=128, num_frames=9, frame_rate=24.0, seed=7)
    assert log.held == [0, 1, 0, 1]


def test_a2v_starts_each_run_without_the_distilled_lora(tmp_path, monkeypatch):
    from ltx_pipelines_mlx import a2vid_two_stage
    from tests.test_frozen_pipeline_streams import _make_a2v

    pipe, *_ = _make_a2v(tmp_path, monkeypatch)
    log = _count_distilled_loras(pipe, monkeypatch, a2vid_two_stage, "guided_denoise_loop", "denoise_loop")
    run = dict(prompt="a singer", audio_path="unused.wav", height=64, width=64, num_frames=9, frame_rate=24.0)
    for _ in range(2):
        pipe.generate_and_save(output_path=str(tmp_path / "out.mp4"), seed=7, stage1_steps=2, **run)
    assert log.held == [0, 1, 0, 1]


def test_an_interrupted_stage_2_does_not_leak_into_the_next_run(tmp_path, monkeypatch):
    from ltx_pipelines_mlx import ti2vid_two_stages as mod
    from tests.test_ltx25_two_stage import _make_two_stage, _stub_generate

    pipe = _make_two_stage(tmp_path, monkeypatch, ltx25=False)
    pipe.low_memory = False
    _stub_generate(pipe, monkeypatch, mod, "guided_denoise_loop")
    pipe._load_vae_encoder = lambda: None
    log = _count_distilled_loras(pipe, monkeypatch, mod, "guided_denoise_loop", "denoise_loop")
    run = dict(prompt="a fox", height=128, width=128, num_frames=9, frame_rate=24.0, seed=7)
    with monkeypatch.context() as m:
        m.setattr(mod, "denoise_loop", lambda **kw: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            pipe.generate_two_stage(**run)
    pipe.generate_two_stage(**run)
    assert log.held == [0, 0, 1]


# ---- DFR: the detailing LoRA belongs to stage 2 ----------------------------------------------------


@_RAM
@_BITS
def test_dfr_starts_each_run_without_the_detailing_lora(tmp_path, monkeypatch, bits, low_ram):
    from tests.test_dfr import _make, _run

    weights = tmp_path / "weights"
    weights.mkdir()
    pack, lora = _pack(weights, _uniform(bits)), _lora(weights)
    monkeypatch.setattr(LTXModelConfig, "from_checkpoint_dir", _REAL_CONFIG_READER)  # the pack checks read it
    pipe, *_ = _make(tmp_path, monkeypatch, low_ram=low_ram)
    monkeypatch.setattr(pipe, "_attach_detailing_lora", DFRPipeline._attach_detailing_lora.__get__(pipe))
    pipe._detailing_lora_path = lora

    def load_tiny(path=None):
        with monkeypatch.context() as m:
            m.setattr(LTXModelConfig, "from_checkpoint_dir", classmethod(lambda cls, _dir: _config()))
            return _orchestration.load_transformer(pack, low_ram_streaming=low_ram)

    pipe._load_transformer_with_optional_streaming = load_tiny

    def load() -> None:
        if pipe.dit is None:
            pipe.dit = load_tiny()

    pipe.load = load
    pipe.dit = None
    seen: list = []

    def loop(**kwargs) -> DenoiseOutput:
        seen.append(_snapshot(kwargs["transformer"]))
        return DenoiseOutput(video_latent=kwargs["video_state"].latent, audio_latent=kwargs["audio_state"].latent)

    monkeypatch.setattr(distilled_mod, "euler_ancestral_denoising_loop", loop)
    _run(pipe)
    _run(pipe)
    clean = _snapshot(load_tiny())
    assert len(seen) == 4
    assert _same(seen[0], clean) and not _same(seen[1], clean)
    assert _same(seen[2], seen[0]) and _same(seen[3], seen[1])


def test_dfr_runs_again_after_its_transformer_was_freed(tmp_path, monkeypatch):
    """``generate_and_save`` frees the transformer under ``low_memory`` with the LoRA still attached to it."""
    from tests.test_dfr import _make, _run

    monkeypatch.setattr(LTXModelConfig, "from_checkpoint_dir", _REAL_CONFIG_READER)
    pipe, *_ = _make(tmp_path, monkeypatch, low_ram=True)
    pipe._detailing_source = object()
    pipe.dit = None
    pipe.load = lambda: setattr(pipe, "dit", SimpleNamespace(_lora_sources=[]))
    _run(pipe)
    assert pipe._detailing_source is None
