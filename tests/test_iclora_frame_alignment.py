"""Regression tests for IC-LoRA reference-video frame alignment (issue #27).

The video VAE encoder requires a (1 + 8k)-frame input. Source files produced
by LTX itself are 8k-trimmed on save, so passing them through unchanged hits
``space_to_depth`` with an unreshapeable frame count. The helper must round
the loader's frame count down to (1 + 8k) before invoking the encoder.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import pytest

from ltx_pipelines_mlx import iclora_utils


@dataclass
class _FakeVideoInfo:
    """Stand-in for ltx_core_mlx.utils.ffmpeg.VideoInfo."""

    width: int = 1280
    height: int = 704
    num_frames: int = 72
    fps: float = 24.0
    duration: float = 3.0
    has_audio: bool = False


class _FakeEncoder:
    """Capture-only encoder; returns a tensor with the right rank but the
    actual values are not exercised — we only assert what got loaded."""

    def encode(self, video: mx.array) -> mx.array:
        b = video.shape[0]
        f_lat = max(1, (video.shape[2] - 1) // 8 + 1)
        return mx.zeros((b, 128, f_lat, 1, 1))


@pytest.fixture
def captured_load(monkeypatch):
    """Patch probe_video_info + loader; capture the frame count passed to the loader."""
    calls: list[int] = []

    def fake_probe(_path: str) -> _FakeVideoInfo:
        return _FakeVideoInfo(num_frames=72)

    def fake_decode(_path, starting_frame: int = 0, frame_cap: int | None = None) -> int:
        calls.append(frame_cap)
        return frame_cap

    def fake_preprocess(frame_cap: int, height: int, width: int) -> mx.array:
        return mx.zeros((1, 3, frame_cap, height, width), dtype=mx.bfloat16)

    monkeypatch.setattr(iclora_utils, "probe_video_info", fake_probe)
    monkeypatch.setattr(iclora_utils, "decode_video_by_frame", fake_decode)
    monkeypatch.setattr(iclora_utils, "video_preprocess", fake_preprocess)
    return calls


def _invoke(num_frames: int, scale: int = 2) -> None:
    """Helper: invoke the helper with a single conditioning at the given target."""
    iclora_utils.append_ic_lora_reference_video_conditionings(
        conditionings=[],
        video_conditioning=[("/fake/path.mp4", 1.0)],
        height=704,
        width=1280,
        num_frames=num_frames,
        video_encoder=_FakeEncoder(),
        reference_downscale_factor=scale,
        frame_rate=24.0,
    )


class TestFrameAlignment:
    """The bug from issue #27: 8k-frame source + naive load → unreshapeable."""

    def test_short_source_aligns_to_1_plus_8k(self, captured_load):
        # File has 72 frames; caller asks for 121. Loader must get 65 (= 1 + 8*8).
        _invoke(num_frames=121)
        assert captured_load == [65], f"expected loader to receive 65 frames, got {captured_load}"

    def test_aligned_source_passes_through(self, captured_load, monkeypatch):
        # File has exactly 73 frames (1 + 8*9); target 121. min=73, k=9, vae=73.
        monkeypatch.setattr(iclora_utils, "probe_video_info", lambda _p: _FakeVideoInfo(num_frames=73))
        _invoke(num_frames=121)
        assert captured_load == [73]

    def test_long_source_capped_at_target(self, captured_load, monkeypatch):
        # File has 200 frames; target 73 (= 1 + 8*9). min=73, k=9, vae=73.
        monkeypatch.setattr(iclora_utils, "probe_video_info", lambda _p: _FakeVideoInfo(num_frames=200))
        _invoke(num_frames=73)
        assert captured_load == [73]

    def test_long_source_with_misaligned_target_rounds_down(self, captured_load, monkeypatch):
        # File has 200 frames; target 121 (= 1 + 8*15). min=121, k=15, vae=121. ✓
        # And a non-aligned target (90): min=90, k=(90-1)//8=11, vae=89.
        monkeypatch.setattr(iclora_utils, "probe_video_info", lambda _p: _FakeVideoInfo(num_frames=200))
        _invoke(num_frames=90)
        assert captured_load == [89]

    def test_multiple_conditionings_each_aligned(self, captured_load, monkeypatch):
        # Two refs of different lengths; each one independently aligned.
        infos = iter([_FakeVideoInfo(num_frames=72), _FakeVideoInfo(num_frames=49)])
        monkeypatch.setattr(iclora_utils, "probe_video_info", lambda _p: next(infos))
        iclora_utils.append_ic_lora_reference_video_conditionings(
            conditionings=[],
            video_conditioning=[("/a.mp4", 1.0), ("/b.mp4", 1.0)],
            height=704,
            width=1280,
            num_frames=121,
            video_encoder=_FakeEncoder(),
            reference_downscale_factor=2,
            frame_rate=24.0,
        )
        # 72 → k=8 → 65; 49 → k=6 → 49
        assert captured_load == [65, 49]

    def test_one_frame_minimum(self, captured_load, monkeypatch):
        # Pathological: source has 1 frame. k = max(1, 0) = 1, vae = 9.
        # The loader will return 1 frame anyway (file capacity), but we send 9.
        monkeypatch.setattr(iclora_utils, "probe_video_info", lambda _p: _FakeVideoInfo(num_frames=1))
        _invoke(num_frames=121)
        assert captured_load == [9]


def test_reference_positions_follow_the_target_frame_rate(captured_load, monkeypatch):
    """Upstream divides the reference's temporal positions by the target fps; 24 must not be assumed."""
    from ltx_core_mlx.utils.positions import compute_video_positions

    monkeypatch.setattr(iclora_utils, "probe_video_info", lambda _p: _FakeVideoInfo(num_frames=49))
    for fps in (24.0, 30.0):
        conds: list = []
        iclora_utils.append_ic_lora_reference_video_conditionings(
            conditionings=conds,
            video_conditioning=[("/fake/path.mp4", 1.0)],
            height=704,
            width=1280,
            num_frames=49,
            video_encoder=_FakeEncoder(),
            reference_downscale_factor=2,
            frame_rate=fps,
        )
        cond = conds[0]
        ref_f, ref_h, ref_w = 7, 1, 1  # the fake encoder returns (1, 128, 7, 1, 1) for a 49-frame reference
        expected = compute_video_positions(ref_f, ref_h, ref_w, frame_rate=fps)
        assert cond.reference_positions.shape == expected.shape
        assert mx.array_equal(cond.reference_positions, expected), fps


@pytest.mark.parametrize(
    ("num_frames", "options", "looped"),
    [
        (25, {}, 1),
        (25, {"loop_still_references": True}, 25),
        (30, {"loop_still_references": True}, 25),
        (8, {"loop_still_references": True}, 1),
        (1, {"loop_still_references": True}, 1),
    ],
)
def test_still_reference_loops_only_when_requested(tmp_path, num_frames, options, looped, capsys):
    """A still encodes once by default, or over the aligned clip length when looping is requested."""
    import numpy as np
    from PIL import Image

    still = tmp_path / "sheet.png"
    Image.fromarray(np.full((64, 96, 3), 200, dtype=np.uint8)).save(still)
    encoded: list[mx.array] = []

    class _Spy(_FakeEncoder):
        def encode(self, video: mx.array) -> mx.array:
            encoded.append(video)
            return super().encode(video)

    conds: list = []
    iclora_utils.append_ic_lora_reference_video_conditionings(
        conds,
        [(str(still), 1.0)],
        height=128,
        width=192,
        num_frames=num_frames,
        video_encoder=_Spy(),
        reference_downscale_factor=1,
        frame_rate=24.0,
        **options,
    )

    messages = capsys.readouterr().out.splitlines()
    if looped == 1:
        assert messages == []
    else:
        assert messages == [f"Reference {still} is a still image: looping it over {looped} frames"]
    (video,) = encoded
    assert video.shape == (1, 3, looped, 128, 192)
    assert mx.array_equal(video, mx.repeat(video[:, :, :1], looped, axis=2)).item()
