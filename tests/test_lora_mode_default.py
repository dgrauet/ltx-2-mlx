"""Default LoRA mode (``LTX2_LORA_MODE`` unset): unfused below 8 bits, fused otherwise (#257).

Fusing re-quantizes the weights. On a 4-bit layer an update smaller than half a grid step mostly
rounds back to the starting value, so a small task LoRA has almost no effect. The rule lives in
``resolve_lora_mode``; these tests check it and every pipeline call site that uses it, on a tiny
model saved and loaded like a real pack.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

import ltx_pipelines_mlx.dfr as dfr_mod
import ltx_pipelines_mlx.ic_lora as ic_mod
from ltx_core_mlx.loader import LoRAAdapter, lora_mode_from_env, resolve_lora_mode
from ltx_core_mlx.loader.block_streaming import StreamingLTXModel
from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
from ltx_pipelines_mlx._base import BasePipeline
from ltx_pipelines_mlx.utils import _orchestration
from tests.test_compute_dtype import _config, _inputs

# One target per block, so a mixed pack can store them at different widths.
_BLOCK_0, _BLOCK_1 = "transformer_blocks.0.attn1.to_q", "transformer_blocks.1.ff.proj_in"
_TARGETS = (_BLOCK_0, _BLOCK_1)
_SITES = ("generate", "ic-lora", "dfr")
_RAM = pytest.mark.parametrize("low_ram", [False, True], ids=["resident", "low-ram"])
_SITE = pytest.mark.parametrize("site", _SITES)

BitsOf = Callable[[str], int | str | None]
# Microscaling modes, as (bits, group_size); an int is affine at group size 64.
_MODES = {"mxfp4": (4, 32), "mxfp8": (8, 32), "nvfp4": (4, 16)}


@pytest.fixture(autouse=True)
def _env_and_config(monkeypatch):
    monkeypatch.delenv("LTX2_LORA_MODE", raising=False)
    monkeypatch.delenv("LTX2_COMPUTE_DTYPE", raising=False)
    monkeypatch.setattr(LTXModelConfig, "from_checkpoint_dir", classmethod(lambda cls, _dir: _config()))


def _uniform(bits: int | str | None) -> BitsOf:
    return lambda _path: bits


def _mixed(path: str) -> int:
    """Block 0 at 8 bits, block 1 at 4 bits."""
    return 8 if path.startswith("transformer_blocks.0.") else 4


def _build(bits_of: BitsOf) -> LTXModel:
    mx.random.seed(0)
    model = LTXModel(_config())
    model.set_dtype(mx.bfloat16)

    def predicate(path: str, module: nn.Module) -> bool | dict:
        if not (path.startswith("transformer_blocks.") and isinstance(module, nn.Linear)):
            return False
        bits = bits_of(path)
        if bits is None or module.weight.shape[-1] % 64:
            return False
        if isinstance(bits, str):
            return {"bits": _MODES[bits][0], "group_size": _MODES[bits][1], "mode": bits}
        return {"bits": bits, "group_size": 64}

    nn.quantize(model, class_predicate=predicate)
    mx.eval(model.parameters())
    return model


def _pack(tmp_path: Path, bits_of: BitsOf) -> Path:
    path = tmp_path / "transformer-distilled.safetensors"
    mx.save_safetensors(str(path), {f"transformer.{k}": v for k, v in tree_flatten(_build(bits_of).parameters())})
    return path


def _lora(tmp_path: Path, targets=_TARGETS, name: str = "lora.safetensors") -> str:
    float_model = LTXModel(_config())
    tensors = {}
    mx.random.seed(3)
    for target in targets:
        out_f, in_f = _layer(float_model, target).weight.shape
        tensors[f"{target}.lora_A.weight"] = (0.05 * mx.random.normal((4, in_f))).astype(mx.bfloat16)
        tensors[f"{target}.lora_B.weight"] = (0.05 * mx.random.normal((out_f, 4))).astype(mx.bfloat16)
    path = tmp_path / name
    mx.save_safetensors(str(path), tensors)
    return str(path)


def _layer(model, path: str):
    node = model
    for part in path.split("."):
        node = node[int(part)] if part.isdigit() else node[part]
    return node


def _pipe(site: str, pack: Path, lora: str, *, low_ram: bool, dit=None):
    """A pipeline reduced to what the call site reads, with the mode parsed as ``__init__`` does."""
    cls = {"generate": BasePipeline, "ic-lora": ic_mod.ICLoraPipeline, "dfr": dfr_mod.DFRPipeline}[site]
    pipe = object.__new__(cls)
    pipe.model_dir = pack.parent
    pipe.verbose = False
    pipe.low_ram_streaming = low_ram
    pipe.lora_mode = lora_mode_from_env()
    if site == "generate":
        pipe._pending_loras = [(lora, 1.0)]
        return pipe
    pipe.dit = dit if dit is not None else _orchestration.load_transformer(pack, low_ram_streaming=low_ram)
    if site == "ic-lora":
        pipe.dev_mode = False
        pipe.distilled_lora_path = None
        pipe.distilled_lora_strength = 0.5
        pipe._lora_paths = [(lora, 1.0)]
    else:
        pipe._detailing_lora_path = lora
        pipe._detailing_adapters = None
        pipe._detailing_source = None
    return pipe


def _apply(site: str, pipe, pack: Path):
    """Run the call site and return the transformer it leaves."""
    if site == "generate":
        return pipe._load_transformer_with_optional_streaming(pack)
    if site == "ic-lora":
        pipe._fuse_loras()
    else:
        pipe._attach_detailing_lora()
    return pipe.dit


def _applied_mode(dit, targets=_TARGETS) -> str:
    if isinstance(dit, StreamingLTXModel):
        modes = {"fused" if src.fuse else "unfused" for src in object.__getattribute__(dit, "_lora_sources")}
    else:
        modes = {"unfused" if isinstance(_layer(dit, t), LoRAAdapter) else "fused" for t in targets}
    assert len(modes) == 1, modes
    return modes.pop()


# ---- the reported bug ----------------------------------------------------------------------------


def _gain(tmp_path: Path, bits: int, relative_size: float) -> float:
    """Share of a small LoRA's update found in the layer's output (1 = as shipped, 0 = no effect).

    Taken along the update's direction: it measures lost signal, not the noise fusing also adds on q8.
    """
    dim, rank = 1024, 128
    mx.random.seed(0)
    model = nn.Module()
    model.layer = nn.Linear(dim, dim, bias=False)
    model.layer.weight = 0.02 * mx.random.normal((dim, dim))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=bits)
    layer = model.layer
    w = mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=64, bits=bits).astype(mx.float32)
    a, b = mx.random.normal((rank, dim)), mx.random.normal((dim, rank))
    b = b * (relative_size * mx.linalg.norm(w) / mx.linalg.norm(b @ a))
    path = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(path), {"diffusion_model.layer.lora_A.weight": a, "diffusion_model.layer.lora_B.weight": b})
    x = mx.random.normal((2048, dim))
    wanted = x @ (b @ a).T
    before = layer(x)
    mx.eval(before)

    pipe = _pipe("ic-lora", tmp_path / "unused", str(path), low_ram=False, dit=model)
    pipe._fuse_loras()
    got = pipe.dit.layer(x) - before
    return ((got * wanted).sum() / (wanted * wanted).sum()).item()


@pytest.mark.parametrize("relative_size", [0.01, 0.036])  # measured range of the 2.5 IC-LoRAs: 0.25-3.6 %
@pytest.mark.parametrize("bits", [8, 4])
def test_a_small_task_lora_survives_in_the_default_mode(tmp_path, bits, relative_size):
    assert _gain(tmp_path, bits, relative_size) > 0.8


# ---- every call site -----------------------------------------------------------------------------


@_RAM
@_SITE
@pytest.mark.parametrize(
    ("bits", "expected"),
    [
        (4, "unfused"),
        (6, "unfused"),
        ("mxfp4", "unfused"),
        ("nvfp4", "unfused"),
        (8, "fused"),
        ("mxfp8", "fused"),
        (None, "fused"),
    ],
    ids=["q4", "q6", "mxfp4", "nvfp4", "q8", "mxfp8", "bf16"],
)
def test_default_mode_per_call_site(tmp_path, caplog, site, low_ram, bits, expected):
    pack, lora = _pack(tmp_path, _uniform(bits)), _lora(tmp_path)
    pipe = _pipe(site, pack, lora, low_ram=low_ram)
    with caplog.at_level(logging.INFO):
        dit = _apply(site, pipe, pack)
    assert _applied_mode(dit) == expected
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LoRA mode:")]
    assert len(lines) == 1 and lines[0].startswith(f"LoRA mode: {expected} (")
    if expected == "unfused":
        width = _MODES[bits][0] if isinstance(bits, str) else bits
        assert f"lowest {width}" in lines[0] and "2 of 2" in lines[0]


@_RAM
@_SITE
@pytest.mark.parametrize(("bits", "mode"), [(4, "fused"), (8, "unfused")])
def test_the_variable_wins_over_the_default(tmp_path, monkeypatch, site, low_ram, bits, mode):
    monkeypatch.setenv("LTX2_LORA_MODE", mode)
    pack, lora = _pack(tmp_path, _uniform(bits)), _lora(tmp_path)
    assert _applied_mode(_apply(site, _pipe(site, pack, lora, low_ram=low_ram), pack)) == mode


@_SITE
@pytest.mark.parametrize("bits", [8, None], ids=["q8", "bf16"])
def test_default_is_bit_identical_to_the_fusion_from_8_bits_up(tmp_path, monkeypatch, site, bits):
    pack, lora = _pack(tmp_path, _uniform(bits)), _lora(tmp_path)
    default = dict(tree_flatten(_apply(site, _pipe(site, pack, lora, low_ram=False), pack).parameters()))
    monkeypatch.setenv("LTX2_LORA_MODE", "fused")
    fused = dict(tree_flatten(_apply(site, _pipe(site, pack, lora, low_ram=False), pack).parameters()))
    base = dict(tree_flatten(_build(_uniform(bits)).parameters()))
    assert default.keys() == fused.keys() == base.keys()
    assert all(default[k].dtype == fused[k].dtype and mx.array_equal(default[k], fused[k]) for k in fused)
    assert not mx.array_equal(default[f"{_BLOCK_0}.weight"], base[f"{_BLOCK_0}.weight"])  # it did fuse


@_SITE
def test_default_leaves_the_4_bit_weights_as_stored(tmp_path, site):
    pack, lora = _pack(tmp_path, _uniform(4)), _lora(tmp_path)
    dit = _apply(site, _pipe(site, pack, lora, low_ram=False), pack)
    base = dict(tree_flatten(_build(_uniform(4)).parameters()))
    got = dict(tree_flatten(dit.parameters()))
    assert all(mx.array_equal(got[k], base[k]) for k in base)


# ---- detach --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("bits", "reloads"), [(4, 0), (8, 1)])
@pytest.mark.parametrize("site", ["ic-lora", "dfr"])
def test_stage_change_detaches_in_place_only_when_unfused(tmp_path, monkeypatch, site, bits, reloads):
    pack, lora = _pack(tmp_path, _uniform(bits)), _lora(tmp_path)
    pipe = _pipe(site, pack, lora, low_ram=False)
    before = _apply(site, pipe, pack)
    real_load, loads = pipe._load_transformer_with_optional_streaming, []
    monkeypatch.setattr(
        pipe, "_load_transformer_with_optional_streaming", lambda p: loads.append(p) or real_load(p), raising=False
    )
    pipe._reload_clean_transformer() if site == "ic-lora" else pipe._detach_detailing_lora()
    assert len(loads) == reloads
    assert (pipe.dit is before) == (reloads == 0)
    base = dict(tree_flatten(_build(_uniform(bits)).parameters()))
    clean = dict(tree_flatten(pipe.dit.parameters()))
    assert clean.keys() == base.keys()
    assert all(mx.array_equal(clean[k], base[k]) for k in base)


@pytest.mark.parametrize("site", ["ic-lora", "dfr"])
def test_stage_change_clears_the_unfused_source_under_low_ram(tmp_path, site):
    pack, lora = _pack(tmp_path, _uniform(4)), _lora(tmp_path)
    pipe = _pipe(site, pack, lora, low_ram=True)
    dit = _apply(site, pipe, pack)
    pipe._reload_clean_transformer() if site == "ic-lora" else pipe._detach_detailing_lora()
    assert pipe.dit is dit
    assert object.__getattribute__(dit, "_lora_sources") == []


# ---- mixed precision and the distilled LoRA ------------------------------------------------------


@_RAM
@_SITE
@pytest.mark.parametrize(
    ("targets", "expected"), [(_TARGETS, "unfused"), ((_BLOCK_1,), "unfused"), ((_BLOCK_0,), "fused")]
)
def test_one_low_bit_target_is_enough_and_other_layers_do_not_count(tmp_path, site, low_ram, targets, expected):
    pack, lora = _pack(tmp_path, _mixed), _lora(tmp_path, targets)
    dit = _apply(site, _pipe(site, pack, lora, low_ram=low_ram), pack)
    assert _applied_mode(dit, targets) == expected


@_SITE
def test_a_mixed_pack_streams_the_default_like_the_resident_model(tmp_path, site):
    pack, lora = _pack(tmp_path, _mixed), _lora(tmp_path)
    resident, streamed = (
        _apply(site, _pipe(site, pack, lora, low_ram=low_ram), pack)(**_inputs(_config()))[0]
        for low_ram in (False, True)
    )
    assert mx.allclose(streamed, resident, atol=1e-4, rtol=1e-4)


@_RAM
@pytest.mark.parametrize(("task", "expected"), [(_BLOCK_0, "fused"), (_BLOCK_1, "unfused")])
def test_ic_lora_dev_mode_fuses_the_distilled_lora_and_ignores_its_targets(tmp_path, low_ram, task, expected):
    """The distilled LoRA touches every layer: counting it would pick unfused on any mixed pack."""
    pack, lora = _pack(tmp_path, _mixed), _lora(tmp_path, (task,), "task.safetensors")
    distilled = _lora(tmp_path, (_BLOCK_0 if task == _BLOCK_1 else _BLOCK_1,), "distilled.safetensors")
    pipe = _pipe("ic-lora", pack, lora, low_ram=low_ram)
    pipe.dev_mode, pipe.distilled_lora_path = True, distilled
    pipe._fuse_loras()
    if low_ram:
        fuse = [src.fuse for src in object.__getattribute__(pipe.dit, "_lora_sources")]
        assert fuse == [expected == "fused", True]
        return
    distilled_target = _BLOCK_0 if task == _BLOCK_1 else _BLOCK_1
    assert _applied_mode(pipe.dit, (task,)) == expected
    assert not isinstance(_layer(pipe.dit, distilled_target), LoRAAdapter)
    assert not mx.array_equal(
        _layer(pipe.dit, distilled_target).weight, _layer(_build(_mixed), distilled_target).weight
    )


# ---- streaming and loading -----------------------------------------------------------------------


def test_streamed_width_is_known_after_the_blocks_were_evicted(tmp_path):
    """--dfr attaches its LoRA after stage 1, when most blocks have left the streamer's dict."""
    pack, lora = _pack(tmp_path, _uniform(4)), _lora(tmp_path, (_BLOCK_0,))
    pipe = _pipe("dfr", pack, lora, low_ram=True)
    mx.eval(pipe.dit(**_inputs(_config())))
    streamer = object.__getattribute__(pipe.dit, "_streamer")
    assert not any(k.startswith("transformer.transformer_blocks.0.") for k in streamer._weights)
    pipe._attach_detailing_lora()
    assert _applied_mode(pipe.dit) == "unfused"


def test_streamed_default_ignores_a_lora_layer_the_model_lacks(tmp_path):
    """Fusing ignores such a key; now that q4 streams unfused by default it must not start to raise."""
    pack, lora = _pack(tmp_path, _uniform(4)), _lora(tmp_path)
    tensors = dict(mx.load(lora))
    tensors["transformer_blocks.0.attn9.to_q.lora_A.weight"] = mx.ones((4, 128))
    tensors["transformer_blocks.0.attn9.to_q.lora_B.weight"] = mx.ones((128, 4))
    extra = str(tmp_path / "extra.safetensors")
    mx.save_safetensors(extra, tensors)
    outputs = []
    for path in (lora, extra):
        dit = _apply("generate", _pipe("generate", pack, path, low_ram=True), pack)
        assert _applied_mode(dit) == "unfused"
        outputs.append(dit(**_inputs(_config()))[0])
    assert mx.array_equal(*outputs)


@pytest.mark.parametrize("bits", [4, 8])
def test_the_transformer_is_built_once(tmp_path, monkeypatch, bits):
    pack, lora = _pack(tmp_path, _uniform(bits)), _lora(tmp_path)
    built = []
    real = LTXModel.__init__
    monkeypatch.setattr(LTXModel, "__init__", lambda self, *a, **k: built.append(1) or real(self, *a, **k))
    _apply("generate", _pipe("generate", pack, lora, low_ram=False), pack)
    assert built == [1]


def test_the_rule_reads_shapes_only(tmp_path):
    pack, lora = _pack(tmp_path, _uniform(4)), _lora(tmp_path)
    weights = {k.removeprefix("transformer."): v for k, v in mx.load(str(pack)).items()}
    before = mx.get_active_memory()
    assert resolve_lora_mode("auto", [lora], weights) == "unfused"
    assert mx.get_active_memory() <= before


def test_auto_without_a_model_is_an_error():
    with pytest.raises(ValueError, match="needs the model"):
        resolve_lora_mode("auto", ["lora.safetensors"], None)
    assert resolve_lora_mode("fused", ["lora.safetensors"], None) == "fused"
