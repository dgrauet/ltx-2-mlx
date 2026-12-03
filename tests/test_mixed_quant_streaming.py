"""``--low-ram`` block streaming over mixed-precision checkpoints.

One shared block module serves every block index. In a mixed checkpoint the same layer can be
quantized with another ``(bits, group_size, mode)`` in another block, or stored as a float weight in
one block and quantized in the next, so :meth:`BlockStreamer.bind` converts the shared block's layers
before loading each block (``BlockStreamer._reconcile_quant_layers``).
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from ltx_core_mlx.loader.block_streaming import BlockLoraSource, BlockStreamer, StreamingLTXModel
from ltx_core_mlx.loader.fuse_loras import apply_loras
from ltx_core_mlx.loader.lora_adapters import LoRAAdapter, _in_out_features, _resolve, attach_loras
from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict
from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
from ltx_core_mlx.utils.weights import apply_quantization


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(64, 32, bias=False)


def _packed(bits: int, mode: str = "affine", group_size: int = 32) -> dict[str, mx.array]:
    w = mx.random.normal((32, 64))
    q = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
    out = {"a.weight": q[0], "a.scales": q[1]}
    if len(q) > 2:
        out["a.biases"] = q[2]
    return out


def _cpu_matmul_t(x: mx.array, w: mx.array) -> mx.array:
    """``x @ w.T`` on the CPU: float32 matmuls on the M5 GPU round like TF32 (~1e-3 relative)."""
    return mx.matmul(x, w.T, stream=mx.cpu)


def _bind(block: nn.Module, weights: dict[str, mx.array]) -> None:
    """The two calls BlockStreamer.bind makes after reading a block's tensors."""
    BlockStreamer._reconcile_quant_layers(block, list(weights.items()))
    block.load_weights(list(weights.items()), strict=True)


class TestReviewRegressions:
    """The reproduction cases from the PR 246 review; quantized references computed with ``_cpu_matmul_t``."""

    def test_quantized_block_then_float_block(self) -> None:
        """Shared block quantized from block 0; a later block stores the same layer as float."""
        block = Block()
        nn.quantize(block, bits=6, group_size=32)
        _bind(block, _packed(6))
        float_w = {"a.weight": mx.random.normal((32, 64)).astype(mx.bfloat16)}
        _bind(block, float_w)
        x = mx.random.normal((2, 64))
        assert mx.allclose(block.a(x), x @ float_w["a.weight"].astype(mx.float32).T, atol=1e-2)

    def test_float_block_then_quantized_block(self) -> None:
        """Shared block float from block 0; a later block stores the same layer quantized."""
        block = Block()
        w = _packed(6)
        _bind(block, w)
        x = mx.random.normal((2, 64))
        ref = _cpu_matmul_t(x, mx.dequantize(w["a.weight"], w["a.scales"], w["a.biases"], group_size=32, bits=6))
        assert mx.allclose(block.a(x), ref, atol=1e-3)

    @pytest.mark.parametrize("first,second", [("mxfp4", "affine"), ("affine", "mxfp4")])
    def test_biases_attribute_consistent_after_mode_switch(self, first: str, second: str) -> None:
        block = Block()
        nn.quantize(block, bits=4, group_size=32, mode=first)
        _bind(block, _packed(4, first))
        w = _packed(4, second)
        _bind(block, w)
        x = mx.random.normal((2, 64))
        ref = _cpu_matmul_t(
            x, mx.dequantize(w["a.weight"], w["a.scales"], w.get("a.biases"), group_size=32, bits=4, mode=second)
        )
        assert mx.allclose(block.a(x), ref, atol=1e-3)
        if second == "affine":
            assert block.a.biases is not None
        else:
            assert getattr(block.a, "biases", None) is None


class TestSharedBlockRebinds:
    def test_float_quantized_float_round_trip(self) -> None:
        """BF16 -> quantized -> BF16 on one shared block, strict load and forward checked each time."""
        block = Block()
        x = mx.random.normal((2, 64))
        for _ in range(2):
            float_w = {"a.weight": mx.random.normal((32, 64)).astype(mx.bfloat16)}
            _bind(block, float_w)
            assert type(block.a) is nn.Linear
            assert "scales" not in block.a and "bits" not in block.a.__dict__
            assert mx.allclose(block.a(x), x @ float_w["a.weight"].astype(mx.float32).T, atol=1e-2)

            w = _packed(8)
            _bind(block, w)
            assert type(block.a) is nn.QuantizedLinear
            ref = _cpu_matmul_t(x, mx.dequantize(w["a.weight"], w["a.scales"], w["a.biases"], group_size=32, bits=8))
            assert mx.allclose(block.a(x), ref, atol=1e-3)

    def test_mxfp4_affine_mxfp4(self) -> None:
        """MXFP4 -> affine -> MXFP4: ``layer.biases`` follows the active mode in both directions."""
        block = Block()
        x = mx.random.normal((2, 64))
        for mode in ("mxfp4", "affine", "mxfp4"):
            w = _packed(4, mode)
            _bind(block, w)
            assert block.a.mode == mode
            ref = _cpu_matmul_t(
                x, mx.dequantize(w["a.weight"], w["a.scales"], w.get("a.biases"), group_size=32, bits=4, mode=mode)
            )
            assert mx.allclose(block.a(x), ref, atol=1e-3)
            if mode == "affine":
                assert block.a.biases is not None and block.a.biases is block.a["biases"]
            else:
                assert block.a.biases is None and "biases" not in block.a

    def test_same_layout_takes_the_fast_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Consecutive blocks with one layout derive nothing and keep the same module object."""
        import ltx_core_mlx.utils.weights as weights_mod

        block = Block()
        _bind(block, _packed(6))
        layer = block.a

        def _fail(*_args, **_kwargs):
            raise AssertionError("derive_quant_params called for an unchanged layout")

        monkeypatch.setattr(weights_mod, "derive_quant_params", _fail)
        w = _packed(6)
        _bind(block, w)
        assert block.a is layer
        assert block.a["weight"] is w["a.weight"]

    def test_attached_lora_survives_conversion_and_detach(self) -> None:
        """A run-time adapter keeps its factors across a layout change, and detach restores the new layout."""
        mx.random.seed(11)
        block = Block()
        w8 = _packed(8)
        _bind(block, w8)
        a = mx.random.normal((4, 64)) * 0.1
        b = mx.random.normal((32, 4)) * 0.1
        sd = StateDict(sd={"a.lora_A.weight": a, "a.lora_B.weight": b}, size=0, dtype=set())
        handle = attach_loras(block, [LoraStateDictWithStrength(sd, 1.0)])
        adapter = block.a
        assert isinstance(adapter, LoRAAdapter)
        factors = {"a.lora_a": adapter["lora_a"], "a.lora_b": adapter["lora_b"]}
        x = mx.random.normal((2, 64))

        for w in (
            {"a.weight": mx.random.normal((32, 64)).astype(mx.bfloat16)},
            _packed(4, "mxfp4"),
            _packed(6),
        ):
            _bind(block, {**w, **factors})
            assert block.a is adapter and isinstance(adapter, LoRAAdapter)
            if "a.scales" in w:
                mode = adapter.mode
                base = mx.dequantize(
                    w["a.weight"], w["a.scales"], w.get("a.biases"), group_size=32, bits=adapter.bits, mode=mode
                )
            else:
                base = w["a.weight"].astype(mx.float32)
            ref = _cpu_matmul_t(x, base) + _cpu_matmul_t(_cpu_matmul_t(x, a), b)
            # The adapter's float32 matmuls run on the GPU (TF32-like rounding on M5), ``ref`` on the CPU.
            assert mx.allclose(block.a(x), ref, rtol=5e-3, atol=1e-2)

        assert handle.detach() == 1
        restored = block.a
        assert type(restored) is nn.QuantizedLinear
        assert (restored.bits, restored.group_size, restored.mode) == (6, 32, "affine")
        assert "lora_a" not in restored
        _bind(block, w8)
        ref = _cpu_matmul_t(x, mx.dequantize(w8["a.weight"], w8["a.scales"], w8["a.biases"], group_size=32, bits=8))
        assert mx.allclose(block.a(x), ref, atol=1e-3)

    def test_compiled_block_retraces_on_a_layout_change(self) -> None:
        """``mx.compile(block, inputs=block)`` follows the converted layout and replays a known layout."""
        block = Block()
        traces = 0

        def _call(x: mx.array) -> mx.array:
            nonlocal traces
            traces += 1
            return block.a(x)

        compiled = mx.compile(_call, inputs=block)
        x = mx.random.normal((2, 64))
        layouts = [
            _packed(8),
            _packed(8),
            {"a.weight": mx.random.normal((32, 64)).astype(mx.bfloat16)},
            _packed(4, "mxfp4"),
            _packed(4, "affine"),
            _packed(8),
        ]
        counts = []
        for w in layouts:
            _bind(block, w)
            y = compiled(x)
            mx.eval(y)
            assert mx.allclose(y, block.a(x), atol=1e-5).item()
            counts.append(traces)
        # One trace per new layout; returning to a traced layout (q8 at the end) reuses its graph.
        assert counts == [1, 1, 2, 3, 4, 4]


# --- End to end: StreamingLTXModel over a mixed checkpoint against the resident model ---------------

PREFIX = "transformer_blocks."

# Block-relative layer -> per-block layout: (bits, group_size, mode), or None for a float layer.
# Every other Linear is affine 8-bit / g32 in every block.
_AFFINE8 = (8, 32, "affine")
_LAYOUTS: dict[str, list[tuple[int, int, str] | None]] = {
    "attn1.to_q": [(4, 32, "mxfp4"), (4, 32, "affine"), (4, 32, "mxfp4")],
    "attn1.to_k": [None, _AFFINE8, None],
    "ff.proj_in": [(6, 32, "affine"), None, (4, 16, "nvfp4")],
    "audio_attn1.to_out": [_AFFINE8, (8, 32, "mxfp8"), _AFFINE8],
}


def _config(num_layers: int = 3) -> LTXModelConfig:
    return LTXModelConfig(
        num_layers=num_layers,
        video_dim=64,
        audio_dim=64,
        video_num_heads=4,
        audio_num_heads=4,
        video_head_dim=16,
        audio_head_dim=16,
        av_cross_num_heads=4,
        av_cross_head_dim=16,
        video_patch_channels=8,
        audio_patch_channels=8,
        ff_mult=2.0,
        timestep_embedding_dim=32,
    )


def _flat(tree, prefix: str = "") -> list[tuple[str, mx.array]]:
    out: list[tuple[str, mx.array]] = []
    if isinstance(tree, mx.array):
        out.append((prefix, tree))
    elif isinstance(tree, dict):
        for k, v in tree.items():
            out += _flat(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            out += _flat(v, f"{prefix}.{i}" if prefix else str(i))
    return out


def _mixed_checkpoint(cfg: LTXModelConfig) -> dict[str, mx.array]:
    """Weights of a float LTXModel, its block Linears quantized per ``_LAYOUTS``."""
    mx.random.seed(0)
    model = LTXModel(cfg)
    mx.eval(model.parameters())
    weights: dict[str, mx.array] = {}
    for key, value in _flat(model.parameters()):
        weights[key] = value.astype(mx.bfloat16) if value.dtype == mx.float32 else value
    for idx, block in enumerate(model.transformer_blocks):
        for path, module in block.named_modules():
            if not isinstance(module, nn.Linear) or not path:
                continue
            layout = _LAYOUTS[path][idx] if path in _LAYOUTS else _AFFINE8
            if layout is None:
                continue
            bits, group_size, mode = layout
            packed = mx.quantize(weights[f"{PREFIX}{idx}.{path}.weight"], group_size=group_size, bits=bits, mode=mode)
            weights[f"{PREFIX}{idx}.{path}.weight"] = packed[0]
            weights[f"{PREFIX}{idx}.{path}.scales"] = packed[1]
            if len(packed) > 2:
                weights[f"{PREFIX}{idx}.{path}.biases"] = packed[2]
    mx.eval(weights)
    return weights


def _resident(cfg: LTXModelConfig, weights: dict[str, mx.array]) -> LTXModel:
    model = LTXModel(cfg)
    apply_quantization(model, weights)
    model.load_weights(list(weights.items()), strict=True)
    return model


def _streamed(
    cfg: LTXModelConfig, weights: dict[str, mx.array], path: Path, sources: list[BlockLoraSource] | None = None
) -> StreamingLTXModel:
    """What ``load_transformer(..., low_ram_streaming=True)`` builds."""
    mx.save_safetensors(str(path), {k: v for k, v in weights.items() if k.startswith(PREFIX)})
    model = LTXModel(cfg)
    model.transformer_blocks = [model.transformer_blocks[0]]
    apply_quantization(model, weights)
    model.load_weights([(k, v) for k, v in weights.items() if not k.startswith(PREFIX)], strict=False)
    return StreamingLTXModel(model, BlockStreamer(path, block_prefix=PREFIX), lora_sources=sources)


def _inputs(cfg: LTXModelConfig) -> dict:
    mx.random.seed(7)
    return dict(
        video_latent=mx.random.normal((1, 24, cfg.video_patch_channels)).astype(mx.bfloat16),
        audio_latent=mx.random.normal((1, 8, cfg.audio_patch_channels)).astype(mx.bfloat16),
        timestep=mx.array([0.5]),
        video_text_embeds=mx.random.normal((1, 6, cfg.video_dim)).astype(mx.bfloat16),
        audio_text_embeds=mx.random.normal((1, 6, cfg.audio_dim)).astype(mx.bfloat16),
    )


def _lora(model: LTXModel, path: Path) -> dict[str, mx.array]:
    """A LoRA on every layer of ``_LAYOUTS``, in every block."""
    mx.random.seed(3)
    tensors: dict[str, mx.array] = {}
    for idx, block in enumerate(model.transformer_blocks):
        for layer_path in _LAYOUTS:
            in_f, out_f = _in_out_features(_resolve(block, layer_path)[2])
            tensors[f"{PREFIX}{idx}.{layer_path}.lora_A.weight"] = (mx.random.normal((4, in_f)) * 0.2).astype(
                mx.bfloat16
            )
            tensors[f"{PREFIX}{idx}.{layer_path}.lora_B.weight"] = (mx.random.normal((out_f, 4)) * 0.2).astype(
                mx.bfloat16
            )
    mx.save_safetensors(str(path), tensors)
    return tensors


def _close(a: mx.array, b: mx.array) -> bool:
    # Compiled vs eager block: a few float32 ULPs.
    return mx.allclose(a, b, atol=1e-4, rtol=1e-4).item()


class TestStreamingMixedCheckpoint:
    def test_streamed_matches_resident(self, tmp_path: Path) -> None:
        cfg = _config()
        weights = _mixed_checkpoint(cfg)
        streamed = _streamed(cfg, weights, tmp_path / "blocks.safetensors")
        inputs = _inputs(cfg)
        v_ref, a_ref = _resident(cfg, weights)(**inputs)
        for _ in range(2):  # the second forward rebinds block 0 after block 2
            v, a = streamed(**inputs)
            mx.eval(v, a, v_ref, a_ref)
            assert _close(v, v_ref) and _close(a, a_ref)

    @pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
    def test_lora_source_matches_resident(self, tmp_path: Path, fuse: bool) -> None:
        cfg = _config()
        weights = _mixed_checkpoint(cfg)
        resident = _resident(cfg, weights)
        lora_path = tmp_path / "lora.safetensors"
        tensors = _lora(resident, lora_path)
        source = BlockLoraSource(lora_path, block_prefix=PREFIX, strength=0.7, fuse=fuse)
        streamed = _streamed(cfg, weights, tmp_path / "blocks.safetensors", [source])
        inputs = _inputs(cfg)
        v_base, a_base = resident(**inputs)
        mx.eval(v_base, a_base)

        lora = [LoraStateDictWithStrength(StateDict(sd=dict(tensors), size=0, dtype=set()), 0.7)]
        if fuse:
            fused = apply_loras(StateDict(sd=dict(_flat(resident.parameters())), size=0, dtype=set()), lora)
            resident.load_weights(list(fused.sd.items()), strict=True)
            handle = None
        else:
            handle = attach_loras(resident, lora)
        v_ref, a_ref = resident(**inputs)
        for _ in range(2):
            v, a = streamed(**inputs)
            mx.eval(v, a, v_ref, a_ref)
            assert _close(v, v_ref) and _close(a, a_ref)
        assert not _close(v, v_base)

        # Dropping the source detaches the adapters from layers converted since the attach.
        if handle is not None:
            handle.detach()
        object.__setattr__(streamed, "_lora_sources", [])
        v, a = streamed(**inputs)
        mx.eval(v, a)
        assert _close(v, v_base) and _close(a, a_base)
