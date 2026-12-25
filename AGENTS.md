# AGENTS.md — ltx-2-mlx

## Project Overview

Pure MLX port of [LTX-2](https://github.com/Lightricks/LTX-2/) (Lightricks) for Apple Silicon. Three-package monorepo mirroring the reference structure:

- **ltx-core-mlx** (`ltx_core_mlx`) — model library: DiT, VAE, audio, text encoder, conditioning
- **ltx-pipelines-mlx** (`ltx_pipelines_mlx`) — generation pipelines: T2V, I2V, A2V, retake, extend, IC-LoRA, HDR IC-LoRA, LipDub, one-stage, two-stage, distilled, DFR
- **ltx-trainer** (`ltx_trainer_mlx`) - ltx-2 training, democratized.

Loads pre-converted MLX weights from the [LTX-2.3](https://huggingface.co/collections/dgrauet/ltx-23) and [LTX 2.5](https://huggingface.co/collections/dgrauet/ltx-25-6a90c410ff65a75f8aeae402) MLX collections on HuggingFace. Weight conversion is handled by [mlx-forge](https://github.com/dgrauet/mlx-forge).

## Tech Stack

- Python 3.11+, `uv` workspace (monorepo with `packages/*`)
- MLX (`mlx>=0.31.0`) — Apple Silicon ML framework (unified CPU/GPU memory)
- `mlx-lm>=0.31.0` — for Gemma 3 text encoder loading
- `safetensors`, `huggingface-hub`, `numpy`
- Linter/formatter: ruff

## Critical Rules

### 1. Metal Memory Management (NON-NEGOTIABLE)

```python
from ltx_core_mlx.utils.memory import aggressive_cleanup

aggressive_cleanup()  # gc.collect() + mx.clear_cache()
```

Call between **every pipeline stage**. MLX Metal cache grows unbounded without explicit cleanup.

### 2. Streaming VAE Decode (NON-NEGOTIABLE)

Never decode all video frames in RAM. Stream frame-by-frame to ffmpeg:

```python
for i in range(num_frames):
    frame = decoder.decode_frame(latents[:, :, i : i + 1])
    ffmpeg_proc.stdin.write(frame_to_bytes(frame))
    del frame
    if i % 8 == 0:
        aggressive_cleanup()
```

### 3. Reference Implementation is ltx-core

**ALWAYS** port from [ltx-core](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-core) (Lightricks official), NOT from mlx-video.

Key reference paths:
- `packages/ltx-core/src/ltx_core/model/transformer/` — DiT architecture
- `packages/ltx-core/src/ltx_core/model/audio_vae/` — Audio VAE + vocoder + BWE
- `packages/ltx-core/src/ltx_core/model/video_vae/` — Video VAE
- `packages/ltx-core/src/ltx_core/conditioning/` — Conditioning system
- `packages/ltx-core/src/ltx_core/components/` — Schedulers, patchifiers, guiders
- `packages/ltx-pipelines/src/ltx_pipelines/` — Pipeline implementations

### 4. No Weight Conversion in This Package

Weight conversion is handled by [mlx-forge](https://github.com/dgrauet/mlx-forge). This package loads pre-converted weights only.

### 5. Positions Must Be in Pixel-Space

Video positions use pixel-space coordinates with causal fix, divided by fps:
- Temporal: `midpoint(max(0, i*8 - 7), i*8 + 1) / fps`
- Spatial: `h * 32 + 16`, `w * 32 + 16`

Audio positions use real-time seconds: `midpoint(max(0, (i-3)*4) * 0.01, max(0, (i-2)*4) * 0.01)`

Never use raw latent indices as positions.

### 6. Per-Token Timesteps for Conditioning

When conditioning (I2V, retake, extend), use per-token timesteps `sigma * denoise_mask`:
- X0Model denoising: `x0 = x_t - per_token_sigma * v` (preserved tokens get sigma=0 → x0=x_t)
- AdaLN: reshape per-token params as `(B, N, P, dim)` not `(B*N, P, dim)`

## Port philosophy

- **Upstream-iso first.** Between a minimal local patch and a fix that mirrors how
  upstream structures the logic (for example reading a value from the checkpoint
  config like upstream's configurator, instead of flipping a dataclass default),
  pick the iso one, even if it is larger.
- **Local additions.** A whole local feature or pipeline with no upstream
  counterpart is removed rather than forked (precedent: `UpscalePipeline`,
  removed in v0.13.0). A small additive CLI extension that keeps upstream's form
  intact is fine (precedent: `--image last`, #167); review it for correctness,
  not for iso.
- **Verify every "upstream divergence" claim before fixing it.** Open the
  upstream file at the cited line (a local clone of Lightricks/LTX-2, not a
  summary) and quote it in the PR. Two audit claims turned out false ("image CRF
  is never applied", "res_2s noise must be seeded from `--seed`"); the second
  "fix" would have shifted every HQ render.
- **"Is it the port or the model?"** Answer it by running the real upstream
  pipeline on a Mac (MPS + `--offload disk`), not hand-written torch goldens.
- **Settled decisions.** Dimensions that are not a multiple of 64 are rounded
  down with a warning, not rejected (the `--height 480` default is not a
  multiple of 64). User-facing sizes are written W×H. The video VAE decode stays
  bf16 like upstream (fp32 decode, PR #41, was declined).

## Validation

- **A/B renders must exercise the change:** a speech reference for lipdub, a
  ≥ 4 s speech-only prompt for audio changes (compare the envelopes), highlights
  for HDR, an input image for I2V or CRF, ≥ 49 frames for motion. Use seed 5.
  Attach the before (main) and after renders to the PR.
- **Speed optimizations:** unit tests are not enough. Before each significant
  commit, run one real `generate` with the flag off (bit-identical to main, or
  > 60 dB) and one with it on (it triggers, finishes, and the output is
  compared with the baseline).
- **Mass renames:** comparing hashes of helpers misses wrappers. Grep every
  forwarder and run at least one end-to-end smoke per pipeline family before a
  release (the v0.14.1 hotfix came from this).
- **Metal watchdog guards** (`mx.eval` every N blocks) stay on for every Apple
  Silicon Mac, with an env var to opt out. Never gate them on a memory or size
  threshold measured on one machine.

## Working on a Mac

- The full test suite peaks at about 15.6 GB RSS and real renders take
  11-17 GB: on a 32 GB Mac, run one at a time, never a suite next to a render.
- Long renders: run them detached with a log file and set
  `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1` (GPU watchdog).
  `tests/test_generate_real_prompt.py` can trip the watchdog while the display
  is on: rerun it alone before blaming a diff.
- After a Metal out-of-memory crash, GPU memory stays locked for the login
  session: log out and back in (or reboot) before retrying.
- In a git worktree, type-check and test the worktree's code, not the editable
  installs of the main checkout:
  `ty check --python <venv> --extra-search-path packages/ltx-pipelines-mlx/src --extra-search-path packages/ltx-core-mlx/src --extra-search-path packages/ltx-trainer/src`,
  and set `PYTHONPATH` to the worktree's packages for pytest.

## Reference documentation

Read the section for the area you change before touching it:

| Doc | Covers |
|---|---|
| [docs/reference/architecture.md](docs/reference/architecture.md) | Package layout, LTX-2.3 model shapes, weight format and key remapping, conditioning system, audio pipeline, guidance (STG / CFG / modality) |
| [docs/reference/cli.md](docs/reference/cli.md) | Every subcommand with examples: low-RAM, IC-LoRA, HDR, two-stage, Prompt Relay, NAG, multi-anchor, A2V, retake / extend, training, interpolation |
| [docs/reference/pipeline-internals.md](docs/reference/pipeline-internals.md) | Two-stage (incl. TeaCache), IC-LoRA, block streaming (`--low-ram`), modality tiling, HDR IC-LoRA |
| [docs/reference/ltx-2.5.md](docs/reference/ltx-2.5.md) | LTX-2.5 packs: sampler, DurationHead, generated keyframes, two-stage, DFR, conv / diffusion decoders, v1 limits |
| [docs/reference/metal-and-runtime.md](docs/reference/metal-and-runtime.md) | Metal watchdog mitigation, AdaLN dedupe, `LTX2_COMPUTE_DTYPE`, `LTX2_LORA_MODE`, `LTX2_SOL_TAU`, `LTX2_GEMMA_MAX_LENGTH`, load ordering |
| [docs/PIPELINES.md](docs/PIPELINES.md) | User guide: which pipeline, every flag |
| [docs/PIPELINE_MATURITY.md](docs/PIPELINE_MATURITY.md) | Stable / Beta / Experimental tiers |

Keep these docs current in the same PR as the behaviour they describe.

## Release Process

The project is pre-1.0 (`0.x.y`). Under that scheme the `0.y` segment serves
as the major version: **breaking changes bump `y`, strictly additive changes
bump `z`**. This is documented at the top of [CHANGELOG.md](CHANGELOG.md)
and applies to every consumer of the package.

### Branch & PR discipline

- `main` is **protected**: PR required, `lint` + `syntax` required (strict:
  branch up to date with `main`), no force-push, no deletion. Direct push is
  blocked.
- **macOS CI is a final check, not the dev loop.** GitHub's macOS runners are
  scarce (jobs can queue for hours), so run the full gate locally before
  pushing (`uv run ruff check packages/ tests/`,
  `uv run ruff format --check packages/ tests/`, `uv run ty check`,
  `uv run pytest tests/ -m "not slow"`) and push a PR once it is ready, not
  every commit. The `test` job runs Python 3.12 only on PRs, the full matrix on
  release PRs, weekly and on demand (`gh workflow run CI`), and is skipped on
  draft PRs, docs-only changes and pushes to `main`
  (`.github/scripts/ci-plan.sh`). Docs that a test compares with the CLI count
  as code: they are listed in `TESTED_DOCS` (`ci.yml`), so add a page there when
  a test starts to read it. The PR title is linted by `pr-title.yml`.
- **The repository owner can replace the macOS job by a local run.** When the head
  commit of a PR carries a successful `local/macos (<python>)` status from the
  owner's account for every Python version of the matrix, the plan job skips the
  macOS job. The status comes from [mac-gate](https://github.com/dgrauet/mac-gate),
  run before pushing, and is tied to the commit: each new push needs a new run.
  Contributors have nothing to do: without the status, the macOS job runs as
  usual. The weekly run always uses GitHub's runners.
- **A green macOS job does not cover the AdaLN deferred gather.** Its three tests in
  `tests/test_adaln_dedupe.py` are skipped on GitHub's runners and in the mac-gate
  VM. After a change to the AdaLN dedupe, also run
  `uv run pytest tests/test_adaln_dedupe.py -m "not slow" -rs` on a Mac, without
  `CI` set, and check that nothing is skipped.
- One PR = one logical concern. Split mixed work into multiple PRs so
  each carries a coherent version bump (see PR #8/#9/#10 splitting the
  upstream PR #212 sync into additive / default-changes / new-pipeline).
- PR titles use conventional-commits prefixes (`feat:`, `fix:`,
  `chore:`, `refactor:`, `docs:`). `commitlint` enforces this.

### Versioning rules

| Change type | Bump | Example |
|---|---|---|
| New pipeline (additive) | `z` | `0.12.0 → 0.12.1` (LipDub) |
| New helper / primitive (additive) | `z` | `0.11.0 → 0.11.1` (diffusion_steps) |
| Internal refactor, public API unchanged | `z` | `0.11.0 → 0.11.1` (ic_lora delegation) |
| Default value change (potentially breaking for callers relying on defaults) | `y` | `0.11.1 → 0.12.0` (TilingConfig / rope defaults) |
| Removal / signature change | `y` | `0.9.x → 0.10.0` (ImageToVideoPipeline removal) |

### Release artifacts (automated via release-please)

Releases are driven by **release-please** (`.github/workflows/release-please.yml`),
mirroring the setup in mlx-forge and smeltr. You no longer hand-bump versions or
hand-cut tags — you just merge conventional-commit feature PRs into `main`.

The flow:

1. **Merge feature PRs** into `main` with conventional-commit subjects
   (`feat:` → `z` bump, `fix:` → `z` bump, `feat!:`/`fix!:` → `y` bump). The
   bump rules in the table above still hold; release-please derives them from
   the commit type. `commitlint` enforces the prefixes.
2. **release-please opens / updates a `chore(main): release X.Y.Z` PR**
   automatically on every push to `main`. It aggregates the unreleased commits
   into the `CHANGELOG.md` entry and bumps the version in all four pyprojects:
   the workspace root via the `python` release-type, and the three
   sub-packages (`ltx-core-mlx`, `ltx-pipelines-mlx`, `ltx-trainer`) via the
   `extra-files` TOML `$.project.version` entries in `release-please-config.json`.
   All four stay in sync by construction.
3. **`relock-on-release.yml` resyncs `uv.lock`** on that release PR
   (gated to the Bot-authored `release-please--` branch), so the lockfile
   always matches the released version — this is what the 0.14.12 release
   missed by hand.
4. **Merging the release PR** makes release-please push the annotated
   `vX.Y.Z` tag on the merge commit **and** create the GitHub Release with the
   CHANGELOG section as notes. No manual `git tag` / `gh release` step.

The release PR is authored by the release GitHub App (`RELEASE_APP_ID` /
`RELEASE_APP_PRIVATE_KEY` secrets), not the default `GITHUB_TOKEN`, so its PR
triggers CI and the relock workflow (a default-token push cannot trigger other
workflows). `.release-please-manifest.json` tracks the last released version;
do not edit it by hand.

**Manual fallback** (only if release-please is broken): bump the four pyprojects
+ `uv.lock` + manifest, add the CHANGELOG entry, open a `chore(release):` PR,
then tag with `git tag -a vX.Y.Z` and `git push origin vX.Y.Z`
(`.github/workflows/release.yml` no longer exists — the tag-listening release
job was superseded by release-please). `scripts/validate_versions.py` checks
four-pyproject coherence for this path.

### Pre-releases (release candidates)

When a release introduces visible behavioural changes that downstream
apps must validate before adopting, cut a **pre-release** first:

- Tag as `vX.Y.Z-rc.N` (e.g. `v0.12.0-rc.1`).
- Mark as **pre-release** in GitHub Releases UI (or `--prerelease`
  on `gh release create`).
- Promote to the stable tag only after downstream validation.

### Maturity tiers

Pipelines are classified Stable / Beta / Experimental in
[docs/PIPELINE_MATURITY.md](docs/PIPELINE_MATURITY.md). CLI `--help`
output for non-Stable subcommands carries a `[beta]` or
`[experimental]` tag. Tier promotion criteria + per-tier stability
guarantees live in that doc.

### Downstream communication

**Out of scope.** External communication with consumer apps / integrators
is owned by Damien. The release process produces the artifacts above —
notifying consumers, drafting changelog announcements, scheduling
upgrades, etc., is not done from this repo.

## Conventions

- Python 3.11+
- Mandatory type hints on all functions
- Google-style docstrings
- ruff for formatting/linting (pre-commit + CI lint job)
- Tests in `tests/` using pytest
- **Conventional commits** (`feat:`, `fix:`, `chore:`, `docs:`,
  `refactor:`, `feat!:` / `fix!:` for breaking) — enforced by
  `commitlint` in CI.
- Package imports: `ltx_core_mlx.*` for core, `ltx_pipelines_mlx.*` for pipelines.
- One PR = one concern + one version bump (see Release Process above).

## Resources

- **ltx-core**: [GitHub](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-core)
- **ltx-pipelines**: [GitHub](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-pipelines)
- **MLX**: [Docs](https://ml-explore.github.io/mlx/) · [GitHub](https://github.com/ml-explore/mlx)
- **mlx-forge**: [GitHub](https://github.com/dgrauet/mlx-forge) — weight conversion
- **Pre-converted weights**: HuggingFace collections for [LTX-2.3](https://huggingface.co/collections/dgrauet/ltx-23) and [LTX-2.5](https://huggingface.co/collections/dgrauet/ltx-25-6a90c410ff65a75f8aeae402)
