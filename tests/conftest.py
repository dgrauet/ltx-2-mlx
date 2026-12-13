"""Shared test fixtures and helpers."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_HUB_DIR = Path.home() / ".cache/huggingface/hub"
_Q8_CANDIDATES = [
    _HUB_DIR / "models--dgrauet--ltx-2.3-mlx-q8" / "snapshots",
]

# A snapshot without this file cannot serve the weight-gated tests.
_REQUIRED_WEIGHT = "transformer-distilled.safetensors"


def find_q8_model_dir() -> Path | None:
    """Find a complete q8 model snapshot, or None if none is usable.

    The hub keeps one snapshot directory per revision, and a revision only
    symlinks the files that were fetched at it -- so a cache can hold a dozen
    partial snapshots (a lone ``config.json``, say) beside the complete ones.
    Any download that resolves a new revision adds another.

    Every candidate is therefore checked and the most recently modified
    *complete* one wins. Picking by name alone silently selects a partial
    snapshot as soon as one sorts last, which skips every weight-gated test
    while the suite still exits 0.
    """
    complete: list[Path] = []
    for candidate in _Q8_CANDIDATES:
        if not candidate.exists():
            continue
        complete += [d for d in candidate.iterdir() if (d / _REQUIRED_WEIGHT).exists()]
    if not complete:
        return None
    return max(complete, key=lambda d: d.stat().st_mtime)


MODEL_DIR = find_q8_model_dir()


def _local_pack(name: str) -> Path | None:
    """Local (non-hub) converted pack, used by the LTX-2.5 contract tests."""
    candidate = Path.home() / "Work/mlx/models" / name
    return candidate if (candidate / "embedded_config.json").exists() else None


LTX25_Q8_DIR = _local_pack("ltx-2.5-mlx-q8")


def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    if not pyfuncitem.get_closest_marker("fp32_matmul") or os.environ.get("MLX_ENABLE_TF32") == "0":
        return None

    import mlx.core as mx

    if mx.default_device() == mx.cpu:
        return None
    x = mx.full((64, 64), 1.0001)
    if mx.array_equal(x @ mx.eye(64), x).item():
        return None

    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", pyfuncitem.nodeid],
        cwd=pyfuncitem.config.rootpath,
        env={**os.environ, "MLX_ENABLE_TF32": "0"},
        check=True,
    )
    return True
