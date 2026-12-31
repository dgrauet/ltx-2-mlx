"""The compiled block of ``--low-ram`` gives the bits of the eager block of a resident model.

``mx.compile`` fuses neighbouring elementwise ops into one generated kernel, and Metal may round a function
such as ``sigmoid`` differently there than in MLX's own kernel. The difference is one unit in the last place, but the
sampler amplifies it: LTX-2.5 renders with and without ``--low-ram`` were 23 to 24 dB apart.

The head sizes are the model's (128 video, 64 audio and cross-modal). MLX has a dedicated attention kernel for them; for
other sizes it composes the attention from separate ops, which ``mx.compile`` fuses differently too.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from ltx_core_mlx.guidance.nag import NAGConfig, NAGGuidance
from ltx_core_mlx.model.transformer.attention import Attention
from ltx_core_mlx.model.transformer.transformer import BasicAVTransformerBlock

VIDEO_DIM, AUDIO_DIM, TOKENS, AUDIO_TOKENS, TEXT_TOKENS = 256, 128, 512, 64, 32


def _assert_same_bits(eager: mx.array, compiled: mx.array) -> None:
    mx.eval(eager, compiled)
    differing = mx.sum(eager != compiled).item()
    assert differing == 0, f"{differing} of {eager.size} values differ"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_gated_attention_compiles_to_the_same_bits(dtype: mx.Dtype) -> None:
    mx.random.seed(5)
    attention = Attention(query_dim=VIDEO_DIM, num_heads=2, head_dim=128, use_rope=False)
    gate = attention.to_gate_logits
    assert gate is not None
    # Real gate logits spread over several units; the default initialisation keeps them near 0.
    gate.weight = mx.random.normal(gate.weight.shape) * 0.2
    attention.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, TOKENS, VIDEO_DIM)).astype(dtype)

    _assert_same_bits(attention(x), mx.compile(attention, inputs=attention)(x))


def _block() -> BasicAVTransformerBlock:
    block = BasicAVTransformerBlock(
        video_dim=VIDEO_DIM,
        audio_dim=AUDIO_DIM,
        video_num_heads=2,
        audio_num_heads=2,
        video_head_dim=128,
        audio_head_dim=64,
        av_cross_num_heads=2,
        av_cross_head_dim=64,
    )
    for _, module in block.named_modules():
        if isinstance(module, Attention):
            module.to_gate_logits.weight = mx.random.normal(module.to_gate_logits.weight.shape) * 0.2
    for name in ("scale_shift_table", "audio_scale_shift_table", "prompt_scale_shift_table"):
        setattr(block, name, mx.random.normal(getattr(block, name).shape) * 0.3)
    return block


@pytest.mark.parametrize("per_token", [False, True], ids=["scalar-adaln", "per-token-adaln"])
@pytest.mark.parametrize("with_nag", [False, True], ids=["plain", "nag"])
def test_block_compiles_to_the_same_bits(per_token: bool, with_nag: bool) -> None:
    mx.random.seed(7)
    block = _block()

    def rand(*shape: int) -> mx.array:
        return mx.random.normal(shape) * 0.5

    def adaln(tokens: int, dim: int) -> mx.array:
        return rand(1, tokens, dim) if per_token else rand(1, dim)

    inputs = {
        "video_hidden": rand(1, TOKENS, VIDEO_DIM),
        "audio_hidden": rand(1, AUDIO_TOKENS, AUDIO_DIM),
        "video_adaln_params": adaln(TOKENS, 9 * VIDEO_DIM),
        "audio_adaln_params": adaln(AUDIO_TOKENS, 9 * AUDIO_DIM),
        "video_prompt_adaln_params": rand(1, 2 * VIDEO_DIM),
        "audio_prompt_adaln_params": rand(1, 2 * AUDIO_DIM),
        "av_ca_video_params": adaln(TOKENS, 4 * VIDEO_DIM),
        "av_ca_audio_params": adaln(AUDIO_TOKENS, 4 * AUDIO_DIM),
        "av_ca_a2v_gate_params": adaln(TOKENS, VIDEO_DIM),
        "av_ca_v2a_gate_params": adaln(AUDIO_TOKENS, AUDIO_DIM),
        "video_text_embeds": rand(1, TEXT_TOKENS, VIDEO_DIM),
        "audio_text_embeds": rand(1, TEXT_TOKENS, AUDIO_DIM),
    }
    if with_nag:
        inputs["nag"] = NAGGuidance.from_config(
            NAGConfig(), rand(1, TEXT_TOKENS, VIDEO_DIM), rand(1, TEXT_TOKENS, AUDIO_DIM)
        )

    eager = block(**inputs)
    compiled = mx.compile(block, inputs=block)(**inputs)

    for e, c in zip(eager, compiled, strict=True):
        _assert_same_bits(e, c)
