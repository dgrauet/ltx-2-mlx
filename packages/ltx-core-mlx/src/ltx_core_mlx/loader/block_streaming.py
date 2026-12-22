"""Block streaming for low-RAM inference on Apple Silicon.

Stream transformer block weights from a memory-mapped safetensors file
into a single shared block module, so peak resident memory stays at
``~1 block`` instead of ``~num_blocks``. MLX-native equivalent of the
upstream ``ltx_core.block_streaming`` package, but radically simpler:

- Apple Silicon has unified memory, so there is no host-to-device copy.
- ``mx.load(path)`` memory-maps safetensors lazily — opening a 20 GB
  file costs ~40 MB RSS until individual arrays are touched.
- MLX has a single command queue, so there are no streams or events to
  coordinate. Per-block ``mx.clear_cache()`` + dropping references is
  sufficient to keep the resident set bounded.

Architecture
------------
- :class:`BlockStreamer` holds the mmap'd weight dict and a key map
  per block. It exposes :meth:`bind`, which loads block ``i``'s weights
  into a caller-provided ``BasicAVTransformerBlock`` instance.
- A pipeline uses a single shared block module and a :class:`BlockStreamer`,
  passing ``block_provider`` to :meth:`LTXModel.__call__` so the iteration
  loop fetches the bound block per index.
- LoRAs come in as :class:`BlockLoraSource` s. With ``fuse=True`` each bound block gets its LoRA
  delta fused in (dequantize -> ``W + B @ A`` -> re-quantize). A source built with
  ``fuse=False`` (what the pipelines pick for task LoRAs on layers below 8 bits) instead
  hands its ``A`` / ``B`` factors to run-time adapters on the shared block
  (:mod:`ltx_core_mlx.loader.lora_adapters`): the
  quantized weights stay as stored, so a small LoRA is not lost to re-quantization.

Memory profile (LTX-2.3 22B bf16)
---------------------------------
Without streaming: ~22 GB resident for the transformer (48 x ~460 MB).
With streaming: ~460 MB for the active block + non-block params (a few
hundred MB) + mmap metadata (~50 MB) ≈ ~1 GB.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

if TYPE_CHECKING:
    from ltx_core_mlx.model.transformer.sparse_attention import SparseAttentionState

__all__ = ["BlockLoraSource", "BlockStreamer", "StreamingLTXModel"]

logger = logging.getLogger(__name__)


class BlockLoraSource:
    """Per-block LoRA A/B matrices indexed by block index.

    Streams LoRA A/B pairs from a memory-mapped safetensors file and
    indexes them by block index so :meth:`BlockStreamer.bind` can fuse
    the matching delta into a streamed block on the fly.

    Args:
        lora_path: Path to LoRA safetensors.
        block_prefix: Prefix the LoRA keys carry **after** optional
            ``sd_ops`` remapping — keys must start with this and be of the
            form ``f"{block_prefix}{idx}.{param}.lora_A.weight"``. NOTE this
            is NOT necessarily the streamer's model-weight prefix:
            ``LTXV_LORA_COMFY_RENAMING_MAP`` produces ``transformer_blocks.``
            (no ``transformer.``), so callers using that map must pass
            ``LTXV_LORA_BLOCK_PREFIX``, not the ``transformer.``-prefixed
            ``BlockStreamer`` prefix. Mixing them silently drops every delta (#52).
        strength: LoRA fusion strength (default 1.0).
        sd_ops: Optional :class:`SDOps` to remap raw safetensors keys
            (e.g. ComfyUI/diffusers → MLX naming via
            ``LTXV_LORA_COMFY_RENAMING_MAP``).
        fuse: ``True`` (default) fuses each block's delta into its weights at
            bind; ``False`` applies it through run-time adapters instead
            (see :class:`StreamingLTXModel`). The pipelines decide with
            :func:`~ltx_core_mlx.loader.lora_adapters.resolve_lora_mode`.
    """

    def __init__(
        self,
        lora_path: str | Path,
        block_prefix: str,
        strength: float = 1.0,
        sd_ops=None,
        fuse: bool = True,
    ) -> None:
        self.strength = strength
        self.fuse = fuse
        self._ranks: dict[str, int] | None = None
        self.block_prefix = block_prefix
        self._lora_path = str(lora_path)
        self._sd_ops = sd_ops
        self._lora_data = mx.load(self._lora_path)

        # block_idx -> param_name -> {"a": full_key, "b": full_key}
        self._block_keys: dict[int, dict[str, dict[str, str]]] = {}
        self._non_block_keys: dict[str, dict[str, str]] = {}
        for raw_key in self._lora_data:
            model_key = sd_ops.apply_to_key(raw_key) if sd_ops is not None else raw_key
            if model_key is None:
                continue
            if not model_key.startswith(block_prefix):
                for suffix, slot in ((".lora_A.weight", "a"), (".lora_B.weight", "b")):
                    if model_key.endswith(suffix):
                        self._non_block_keys.setdefault(model_key[: -len(suffix)], {})[slot] = raw_key
                        break
                continue
            rest = model_key[len(block_prefix) :]
            idx_str, _, param_path = rest.partition(".")
            try:
                block_idx = int(idx_str)
            except ValueError:
                continue
            for suffix, slot in ((".lora_A.weight", "a"), (".lora_B.weight", "b")):
                if param_path.endswith(suffix):
                    param_name = param_path[: -len(suffix)]
                    self._block_keys.setdefault(block_idx, {}).setdefault(param_name, {})[slot] = raw_key
                    break

    def has_block(self, block_idx: int) -> bool:
        """Return True iff the LoRA contains at least one matched A/B pair for block_idx."""
        block = self._block_keys.get(block_idx)
        if not block:
            return False
        return any("a" in slots and "b" in slots for slots in block.values())

    def get_block_lora_dict(self, block_idx: int) -> dict[str, mx.array]:
        """Return per-block LoRA dict shaped like ``{param.lora_A.weight: array, ...}``.

        The keys use the param name relative to the block (the same keys
        that :meth:`BlockStreamer.bind` would load). ``apply_loras`` from
        ``ltx_core_mlx.loader.fuse_loras`` consumes this format directly.
        """
        out: dict[str, mx.array] = {}
        block = self._block_keys.get(block_idx, {})
        for param_name, slots in block.items():
            if "a" not in slots or "b" not in slots:
                continue
            out[f"{param_name}.lora_A.weight"] = self._lora_data[slots["a"]]
            out[f"{param_name}.lora_B.weight"] = self._lora_data[slots["b"]]
        return out

    def ranks(self) -> dict[str, int]:
        """Largest rank per block-relative layer path, over every block (the adapter layout)."""
        if self._ranks is None:
            ranks: dict[str, int] = {}
            for block in self._block_keys.values():
                for param_name, slots in block.items():
                    if "a" in slots and "b" in slots:
                        rank = int(self._lora_data[slots["a"]].shape[0])
                        ranks[param_name] = max(ranks.get(param_name, 0), rank)
            self._ranks = ranks
        return self._ranks

    def get_non_block_lora_dict(self) -> dict[str, mx.array]:
        """Resident projection/AdaLN factors, in the inner model's namespace."""
        out: dict[str, mx.array] = {}
        for path, slots in self._non_block_keys.items():
            if "a" in slots and "b" in slots:
                out[f"{path}.lora_A.weight"] = self._lora_data[slots["a"]]
                out[f"{path}.lora_B.weight"] = self._lora_data[slots["b"]]
        return out

    def factor_dtype(self) -> mx.Dtype:
        """Storage dtype of the LoRA factors (the dtype the adapters are laid out in)."""
        for block in self._block_keys.values():
            for slots in block.values():
                if "a" in slots:
                    return self._lora_data[slots["a"]].dtype
        return mx.bfloat16

    def get_block_factors(self, block_idx: int) -> dict[str, tuple[mx.array, mx.array]]:
        """``{layer path: (A, B)}`` for one block, as stored (strength not applied)."""
        out: dict[str, tuple[mx.array, mx.array]] = {}
        for param_name, slots in self._block_keys.get(block_idx, {}).items():
            if "a" in slots and "b" in slots:
                out[param_name] = (self._lora_data[slots["a"]], self._lora_data[slots["b"]])
        return out

    def close(self) -> None:
        self._lora_data = {}
        self._block_keys = {}
        self._non_block_keys = {}
        self._ranks = None


class BlockStreamer:
    """Stream transformer block weights from mmap'd safetensors.

    Args:
        weight_paths: One or more ``.safetensors`` paths whose union
            contains every key for the streamed blocks. Loaded via
            :func:`mlx.core.load` which memory-maps the file.
        block_prefix: State-dict key prefix that identifies block
            weights, e.g. ``"transformer.transformer_blocks."``. Keys
            of the form ``f"{block_prefix}{i}.{rest}"`` (where ``i`` is
            an integer) are treated as block ``i``'s weights.

    Notes:
        After construction, :meth:`block_count` returns the number of
        distinct block indices found, and :meth:`block_keys(i)` lists
        the per-block parameter names that will be bound by
        :meth:`bind`. The mmap'd dict is held until :meth:`close` is
        called.
    """

    def __init__(
        self,
        weight_paths: str | Path | Iterable[str | Path],
        block_prefix: str,
    ) -> None:
        if isinstance(weight_paths, str | Path):
            weight_paths = [weight_paths]
        self._weight_paths = [str(p) for p in weight_paths]
        self._block_prefix = block_prefix

        # Merge all safetensors files. mx.load mmaps each one, so cost is
        # roughly metadata-only until individual arrays are touched.
        self._weights = self._reload_dict()

        # Build per-block key map: idx -> list[(full_key, param_name)].
        self._block_key_map: dict[int, list[tuple[str, str]]] = {}
        for full_key in self._weights:
            if not full_key.startswith(self._block_prefix):
                continue
            rest = full_key[len(self._block_prefix) :]
            idx_str, _, param_name = rest.partition(".")
            try:
                block_idx = int(idx_str)
            except ValueError:
                continue
            self._block_key_map.setdefault(block_idx, []).append((full_key, param_name))

        if not self._block_key_map:
            raise ValueError(
                f"BlockStreamer found no keys matching prefix {block_prefix!r} "
                f"in {weight_paths!r}. Check the prefix or the safetensors content."
            )

        # Shapes of every block's quantized layers, taken now: bind() evicts blocks from the dict.
        from ltx_core_mlx.loader.lora_adapters import quantized_layer_cols

        self._quantized_cols = quantized_layer_cols(
            {
                f"transformer_blocks.{idx}.{param_name}": self._weights[full_key]
                for idx, keys in self._block_key_map.items()
                for full_key, param_name in keys
            }
        )

    @property
    def block_count(self) -> int:
        """Number of distinct block indices discovered in the safetensors."""
        return len(self._block_key_map)

    @property
    def block_prefix(self) -> str:
        return self._block_prefix

    def block_keys(self, idx: int) -> list[str]:
        """Per-block parameter names (without the ``{prefix}{idx}.`` part)."""
        if idx not in self._block_key_map:
            raise KeyError(f"block {idx} not in streamer (have {sorted(self._block_key_map)})")
        return [param_name for _full, param_name in self._block_key_map[idx]]

    def quantized_layer_cols(self) -> dict[str, tuple[int, int]]:
        """``{"transformer_blocks.{i}.{layer}": (packed weight columns, scales columns)}`` over all blocks."""
        return dict(self._quantized_cols)

    def resident_weights(self, prefix: str) -> dict[str, mx.array]:
        """The weights under ``prefix`` that are not block weights, with ``prefix`` stripped.

        These stay resident in the streamed model (AdaLN, input/output projections, ...).
        The arrays are the mmap'd ones: nothing is read until they are evaluated.
        """
        return {
            key[len(prefix) :]: value
            for key, value in self._weights.items()
            if key.startswith(prefix) and not key.startswith(self._block_prefix)
        }

    def bind(
        self,
        block: nn.Module,
        idx: int,
        evict_previous: int | None = None,
        lora_sources: list[BlockLoraSource] | None = None,
        cast_dtype: mx.Dtype | None = None,
    ) -> None:
        """Load block ``idx``'s weights into ``block`` in-place.

        Internally calls :func:`mlx.nn.Module.load_weights`. After this
        returns, ``block``'s parameters reference the safetensors-mapped
        arrays for index ``idx``. A subsequent :meth:`bind` to a
        different ``idx`` rebinds them, releasing the previous arrays
        from the block's parameter tree.

        Args:
            block: Target ``BasicAVTransformerBlock``-shaped module.
                Its parameter tree must match the keys returned by
                :meth:`block_keys`.
            idx: Block index to load.
            evict_previous: If given, drop the cached array references
                for that block index from the internal weight dict
                before binding. The streamer holds refs to every
                block's weights; without eviction, those refs prevent
                GC even after the bound block is replaced. For
                streaming inference, pass the previously-bound index
                so peak resident memory stays at ~one block.
            cast_dtype: If given, cast the float parameters of the block's
                attention / feed-forward modules to this dtype after any LoRA
                fusion (streamed counterpart of ``LTXModel.set_compute_dtype``).
                The AdaLN tables keep their stored dtype.
        """
        if idx not in self._block_key_map:
            raise KeyError(f"block {idx} not in streamer")
        if evict_previous is not None and evict_previous in self._block_key_map:
            for full_key, _ in self._block_key_map[evict_previous]:
                self._weights.pop(full_key, None)
        # Re-mmap if the requested block's keys have already been evicted
        # (typical after a full forward sweep through all 48 blocks).
        sample_key = self._block_key_map[idx][0][0]
        if sample_key not in self._weights:
            self._weights = self._reload_dict()
        weights = [(param_name, self._weights[full_key]) for full_key, param_name in self._block_key_map[idx]]

        fused_sources = [src for src in lora_sources or [] if src.fuse]
        unfused_sources = [src for src in lora_sources or [] if not src.fuse]
        if fused_sources:
            weights = self._fuse_lora_into_block(weights, idx, fused_sources)
        if unfused_sources:
            weights = weights + self._lora_factors_for_block(block, idx, unfused_sources)

        if cast_dtype is not None:
            prefixes = tuple(f"{name}." for name, _ in block.compute_modules())
            floats = (mx.float16, mx.bfloat16, mx.float32)
            weights = [
                (name, w.astype(cast_dtype) if name.startswith(prefixes) and w.dtype in floats else w)
                for name, w in weights
            ]

        self._reconcile_quant_layers(block, weights)
        block.load_weights(weights, strict=True)

    @staticmethod
    def _reconcile_quant_layers(
        block: nn.Module,
        weights: list[tuple[str, mx.array]],
    ) -> None:
        """Match the shared block's linear layers to the layout of the block about to be bound.

        One shared block module serves every block index, and its layout comes from whichever
        block configured it first. In a mixed-precision checkpoint the same layer can be stored
        at another bit width, group size or mode in another block, or as a float weight in one
        block and quantized in the next. ``load_weights(strict=True)`` would then fail on
        missing or unexpected ``scales`` / ``biases`` or on a shape mismatch, so before each
        bind this method converts every layer whose incoming tensors differ in layout:
        ``nn.Linear`` <-> ``nn.QuantizedLinear``, or a ``QuantizedLinear`` to new
        ``(bits, group_size, mode)``.

        Layers are converted in place (class and attributes), not replaced: a run-time LoRA
        adapter on the layer (:func:`~ltx_core_mlx.loader.lora_adapters.attach_loras`) keeps
        its factors and stays the object its :class:`AttachedLoras` handle refers to. The
        packed shapes, the scales dtype and the presence of ``biases`` determine the layout,
        so the compiled shared block sees a different input signature after any conversion
        and retraces instead of replaying a graph built for the old layout.

        A layer whose incoming tensors match its current layout is skipped without deriving
        anything, so a uniform checkpoint, and consecutive blocks that share a layout, pay
        only a shape comparison per layer. The incoming arrays of a converted layer are
        installed directly; the following ``load_weights`` call still checks every key and shape.

        Args:
            block: Shared block module, modified in place.
            weights: ``(param_name, array)`` pairs about to be loaded into ``block``.

        Raises:
            ValueError: If a layer's incoming quantized tensors are not a valid MLX
                quantization of its ``in_features``.
        """
        from ltx_core_mlx.loader.lora_adapters import LoRAAdapter, _adapter_class, _in_out_features
        from ltx_core_mlx.utils.weights import derive_quant_params, infer_quant_mode

        wdict = dict(weights)
        for path, module in block.named_modules():
            if not isinstance(module, (nn.Linear, nn.QuantizedLinear)):
                continue
            new_w = wdict.get(f"{path}.weight")
            if new_w is None:
                continue
            new_s = wdict.get(f"{path}.scales")
            new_b = wdict.get(f"{path}.biases")
            if BlockStreamer._same_layout(module, new_w, new_s, new_b):
                continue

            in_features = _in_out_features(module)[0]
            adapted = isinstance(module, LoRAAdapter)
            if new_s is None:
                module.__class__ = _adapter_class(nn.Linear) if adapted else nn.Linear
                for name in ("scales", "biases"):
                    module.pop(name, None)
                for name in ("bits", "group_size", "mode", "biases"):
                    module.__dict__.pop(name, None)
                module.weight = new_w
                continue

            bits, group_size = derive_quant_params(in_features, int(new_w.shape[-1]), int(new_s.shape[-1]))
            mode = infer_quant_mode(bits, group_size, has_biases=new_b is not None, scales_dtype=new_s.dtype)
            module.__class__ = _adapter_class(nn.QuantizedLinear) if adapted else nn.QuantizedLinear
            module.bits = bits
            module.group_size = group_size
            module.mode = mode
            module.weight = new_w
            module.scales = new_s
            # Attribute assignment, not ``module["biases"]``: an MXFP/NVFP layer holds ``biases = None`` as a
            # plain attribute, which a dict-only write would leave in place, so ``layer.biases`` would read
            # None on an affine layer. ``module.biases = None`` likewise drops the dict entry.
            module.biases = new_b

    @staticmethod
    def _same_layout(
        module: nn.Module,
        weight: mx.array,
        scales: mx.array | None,
        biases: mx.array | None,
    ) -> bool:
        """Whether ``module`` already has the layout of the incoming ``weight`` / ``scales`` / ``biases``.

        Args:
            module: A ``nn.Linear`` or ``nn.QuantizedLinear`` of the shared block.
            weight: Incoming ``<layer>.weight`` (packed when ``scales`` is given).
            scales: Incoming ``<layer>.scales``, or ``None`` for a float layer.
            biases: Incoming ``<layer>.biases`` (affine zero points), or ``None``.

        Returns:
            ``True`` when the class, the weight shape, the scales shape and kind (``uint8``
            microscaling vs float affine) and the presence of ``biases`` all match.
        """
        if scales is None:
            return not isinstance(module, nn.QuantizedLinear) and module["weight"].shape == weight.shape
        if not isinstance(module, nn.QuantizedLinear) or "scales" not in module:
            return False
        current = module["scales"]
        return (
            module["weight"].shape == weight.shape
            and current.shape == scales.shape
            and (current.dtype == mx.uint8) == (scales.dtype == mx.uint8)
            and ("biases" in module) == (biases is not None)
        )

    @staticmethod
    def _fuse_lora_into_block(
        weights: list[tuple[str, mx.array]],
        idx: int,
        lora_sources: list[BlockLoraSource],
    ) -> list[tuple[str, mx.array]]:
        """Apply each source's LoRA delta to the block's weights.

        Reuses :func:`ltx_core_mlx.loader.fuse_loras.apply_loras`, which
        is already quantization-aware (dequantize → fuse → re-quantize
        for q8 / q4 layers). Builds a per-block ``StateDict`` that
        contains only this block's parameters and feeds it through.
        """
        # Lazy-import to avoid loader↔block_streaming cycles at module load.
        from ltx_core_mlx.loader.fuse_loras import apply_loras
        from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict

        block_sd_dict: dict[str, mx.array] = dict(weights)
        block_sd = StateDict(sd=block_sd_dict, size=0, dtype=set())

        lora_sd_and_strengths: list[LoraStateDictWithStrength] = []
        for src in lora_sources:
            if not src.has_block(idx):
                continue
            lsd = StateDict(sd=src.get_block_lora_dict(idx), size=0, dtype=set())
            lora_sd_and_strengths.append(LoraStateDictWithStrength(lsd, src.strength))

        if not lora_sd_and_strengths:
            return weights

        fused = apply_loras(block_sd, lora_sd_and_strengths)
        return list(fused.sd.items())

    @staticmethod
    def _lora_factors_for_block(
        block: nn.Module,
        idx: int,
        lora_sources: list[BlockLoraSource],
    ) -> list[tuple[str, mx.array]]:
        """``lora_a`` / ``lora_b`` values of the shared block's adapters for block ``idx``.

        The adapters were laid out by :meth:`StreamingLTXModel._sync_lora_adapters`: per layer,
        the ranks of the sources stacked in order, each at the source's largest rank over all
        blocks. A source with no factors for that layer in this block (or a smaller rank there)
        contributes zeros, so the parameter shapes, and the compiled block, stay the same.
        ``B`` is scaled by the strength in float32, as :func:`attach_loras` does.
        """
        from ltx_core_mlx.loader.lora_adapters import _in_out_features, _resolve

        paths = sorted({path for src in lora_sources for path in src.ranks()})
        per_source = [src.get_block_factors(idx) for src in lora_sources]
        out: list[tuple[str, mx.array]] = []
        for path in paths:
            found = _resolve(block, path)
            if found is None:
                continue  # no such layer: ignored, as when fusing or attaching to a resident model
            layer = found[2]
            if "lora_a" not in layer:
                raise RuntimeError(f"streamed block layer '{path}' has no LoRA adapter; sync the adapters first")
            in_features, out_features = _in_out_features(layer)
            dtype = layer["lora_a"].dtype
            a_parts: list[mx.array] = []
            b_parts: list[mx.array] = []
            for src, factors in zip(lora_sources, per_source, strict=True):
                rank = src.ranks().get(path, 0)
                if rank == 0:
                    continue
                a = mx.zeros((rank, in_features), dtype=mx.float32)
                b = mx.zeros((out_features, rank), dtype=mx.float32)
                if path in factors:
                    fa, fb = factors[path]
                    r = int(fa.shape[0])
                    a = mx.concatenate([fa.astype(mx.float32), a[r:]], axis=0) if r < rank else fa.astype(mx.float32)
                    fb = fb.astype(mx.float32) * src.strength
                    b = mx.concatenate([fb, b[:, r:]], axis=1) if r < rank else fb
                a_parts.append(a)
                b_parts.append(b)
            out.append((f"{path}.lora_a", mx.concatenate(a_parts, axis=0).astype(dtype)))
            out.append((f"{path}.lora_b", mx.concatenate(b_parts, axis=1).astype(dtype)))
        return out

    def _reload_dict(self) -> dict[str, mx.array]:
        """Re-mmap all weight files into a fresh dict."""
        merged: dict[str, mx.array] = {}
        for path in self._weight_paths:
            merged.update(mx.load(path))
        return merged

    def close(self) -> None:
        """Release the mmap'd dict. After this the streamer is unusable."""
        self._weights = {}
        self._block_key_map = {}


class StreamingLTXModel(nn.Module):
    """Drop-in LTXModel replacement that streams transformer blocks.

    Wraps an ``LTXModel`` whose ``transformer_blocks`` list has been
    truncated to a single block, and a :class:`BlockStreamer` over the
    full transformer safetensors. On ``__call__`` it builds a
    block_provider that binds each requested block index into the
    single shared block before the model runs forward.

    Constraints:
        - The wrapped ``LTXModel`` must have exactly one entry in
          ``transformer_blocks``. The pipeline is responsible for
          dropping the other ``num_layers - 1`` blocks before
          constructing this wrapper (otherwise quantization +
          materialization at load time defeats the streaming goal).
        - The wrapped model's ``config.num_layers`` is the iteration
          count seen by the block_provider; the streamer must contain
          that many block indices.

    Args:
        model: Underlying ``LTXModel`` with one block + non-block
            weights already loaded.
        streamer: ``BlockStreamer`` over the transformer safetensors.

    Attribute proxying:
        Unknown attribute reads are forwarded to the wrapped model so
        callers (e.g. ``X0Model``) can read ``self.config`` etc.
    """

    def __init__(
        self,
        model: nn.Module,
        streamer: BlockStreamer,
        lora_sources: list[BlockLoraSource] | None = None,
    ) -> None:
        super().__init__()
        # Register the inner model as a child so its parameters are
        # visible to nn.Module machinery (load_weights, parameters()).
        # Use the alias ``inner`` instead of ``_model`` to avoid the
        # leading-underscore-name shadowing nn.Module would attempt
        # via __getattr__.
        self.inner = model
        shared = model.transformer_blocks[0]
        # Pre-compile the shared block forward. Passing ``inputs=shared``
        # tells mx.compile that the block's parameters can vary between
        # calls, so streamer.bind() rebinds the weights without
        # invalidating the compiled graph. Compiled kernels make each
        # block forward fast enough that 48 sequential mx.eval syncs
        # don't trip the macOS Metal "Impacting Interactivity" watchdog.
        # Empirically this also halves peak Metal (~2.8 GB vs ~4.4 GB).
        compiled = mx.compile(shared, inputs=shared)
        # Store the streamer + shared block + compiled fn in the
        # instance __dict__ directly so they don't show up in
        # parameters().
        object.__setattr__(self, "_streamer", streamer)
        object.__setattr__(self, "_shared_block", shared)
        object.__setattr__(self, "_compiled_block", compiled)
        object.__setattr__(self, "_lora_sources", lora_sources or [])
        object.__setattr__(self, "_cast_dtype", None)
        object.__setattr__(self, "_lora_adapters", None)
        object.__setattr__(self, "_lora_layout", ())
        object.__setattr__(self, "_non_block_lora_layout", ())
        object.__setattr__(self, "_non_block_lora_originals", {})
        object.__setattr__(self, "_non_block_lora_adapters", None)
        # The inner model's overflow guard drops the compute dtype through this wrapper,
        # so that later binds stop casting too (weak: the wrapper owns the model).
        object.__setattr__(model, "_compute_dtype_owner", weakref.ref(self))

    def set_compute_dtype(self, dtype: mx.Dtype | None) -> None:
        """Streamed ``LTXModel.set_compute_dtype``: every block is cast as it is bound."""
        inner = super().__getattr__("inner")
        inner.set_compute_dtype(dtype)
        shared = object.__getattribute__(self, "_shared_block")
        # The compiled block bakes the module dtypes in when it is traced: retrace.
        object.__setattr__(self, "_compiled_block", mx.compile(shared, inputs=shared))
        object.__setattr__(self, "_cast_dtype", dtype)

    def quantized_layer_cols(self) -> dict[str, tuple[int, int]]:
        """Stored shapes of every quantized layer: all the streamed blocks, not only the bound one, and the rest.

        See :func:`~ltx_core_mlx.loader.lora_adapters.quantized_layer_cols`.
        """
        from mlx.utils import tree_flatten

        from ltx_core_mlx.loader.lora_adapters import quantized_layer_cols

        inner = super().__getattr__("inner")
        resident = {k: v for k, v in tree_flatten(inner.parameters()) if not k.startswith("transformer_blocks.")}
        return quantized_layer_cols(resident) | object.__getattribute__(self, "_streamer").quantized_layer_cols()

    def set_sparse_attention(self, state: SparseAttentionState | None) -> None:
        """Streamed ``LTXModel.set_sparse_attention``: the state follows the block bound into the shared block.

        While it is on, forwards run the eager shared block: the compiled one would replay the tau and routing of
        the step it was traced on.
        """
        inner = super().__getattr__("inner")
        inner.set_sparse_attention(state)

    def _sync_lora_adapters(self) -> None:
        """Lay out run-time LoRA adapters on the shared block for the current unfused sources.

        Pipelines add and remove :class:`BlockLoraSource` s by replacing ``_lora_sources``; this
        runs before every forward and only acts when the set of ``fuse=False`` sources changed.
        Each targeted layer of the shared block becomes an adapter (the class of
        :func:`~ltx_core_mlx.loader.lora_adapters.attach_loras`) whose rank is the sum of the
        sources' largest ranks for that layer; :meth:`BlockStreamer.bind` then loads each block's
        factors into it. The compiled block is retraced, since the parameter tree changed.
        """
        from ltx_core_mlx.loader.lora_adapters import _in_out_features, _resolve, attach_loras
        from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict

        sources = [src for src in object.__getattribute__(self, "_lora_sources") if not src.fuse]
        layout = tuple(id(src) for src in sources)
        if layout == object.__getattribute__(self, "_lora_layout"):
            return
        shared = object.__getattribute__(self, "_shared_block")
        handle = object.__getattribute__(self, "_lora_adapters")
        if handle is not None:
            handle.detach()
            handle = None
        if sources:
            sd: dict[str, mx.array] = {}
            for path in sorted({p for src in sources for p in src.ranks()}):
                found = _resolve(shared, path)
                if found is None:
                    logger.info("LoRA layer '%s' is not in the streamed block (ignored, as when fusing)", path)
                    continue
                rank = sum(src.ranks().get(path, 0) for src in sources)
                in_features, out_features = _in_out_features(found[2])
                dtype = next(src.factor_dtype() for src in sources if path in src.ranks())
                sd[f"{path}.lora_A.weight"] = mx.zeros((rank, in_features), dtype=dtype)
                sd[f"{path}.lora_B.weight"] = mx.zeros((out_features, rank), dtype=dtype)
            handle = attach_loras(shared, [LoraStateDictWithStrength(StateDict(sd=sd, size=0, dtype=set()), 1.0)])
        object.__setattr__(self, "_lora_adapters", handle)
        object.__setattr__(self, "_lora_layout", layout)
        object.__setattr__(self, "_compiled_block", mx.compile(shared, inputs=shared))

    def _sync_non_block_loras(self) -> None:
        """Apply resident LoRA factors once, and restore them when sources change.

        BlockStreamer only visits repeated blocks. Distilled LoRAs also update
        input/output projections and AdaLN; dropping those silently changes the
        model. Keep only their original resident arrays so clearing/replacing
        sources restores the base, just as rebinding a streamed block does.
        """
        from mlx.utils import tree_flatten

        from ltx_core_mlx.loader.fuse_loras import apply_loras
        from ltx_core_mlx.loader.lora_adapters import attach_loras
        from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict

        sources = object.__getattribute__(self, "_lora_sources")
        layout = tuple((src, src.strength, src.fuse) for src in sources)
        if layout == object.__getattribute__(self, "_non_block_lora_layout"):
            return
        inner = super().__getattr__("inner")
        handle = object.__getattribute__(self, "_non_block_lora_adapters")
        if handle is not None:
            handle.detach()
        originals = object.__getattribute__(self, "_non_block_lora_originals")
        if originals:
            inner.load_weights(list(originals.items()), strict=False)

        fused, unfused = [], []
        targets: set[str] = set()
        for src in sources:
            sd = src.get_non_block_lora_dict()
            if not sd:
                continue
            item = LoraStateDictWithStrength(StateDict(sd=sd, size=0, dtype=set()), src.strength)
            (fused if src.fuse else unfused).append(item)
            for key in sd:
                if key.endswith(".lora_A.weight"):
                    path = key[: -len(".lora_A.weight")]
                    targets.update(f"{path}.{suffix}" for suffix in ("weight", "scales", "biases"))

        originals = {k: v for k, v in tree_flatten(inner.parameters()) if k in targets} if targets else {}
        if fused:
            result = apply_loras(StateDict(sd=originals, size=0, dtype=set()), fused)
            inner.load_weights(list(result.sd.items()), strict=False)
        handle = attach_loras(inner, unfused) if unfused else None
        object.__setattr__(self, "_non_block_lora_originals", originals)
        object.__setattr__(self, "_non_block_lora_adapters", handle)
        object.__setattr__(self, "_non_block_lora_layout", layout)

    def swap_checkpoint(self, streamer: BlockStreamer) -> None:
        """Run another checkpoint of the same model: stream its blocks and load its resident weights.

        ``--low-ram`` stage 2 swaps the dev transformer for the pre-fused distilled one, which also
        differs outside the blocks (AdaLN, input/output projections). Replacing only the streamer
        kept the first checkpoint's resident weights. LoRA sources stay attached: their resident
        factors are applied again, on the new weights, at the next forward.

        Args:
            streamer: Streamer over the new checkpoint; it replaces (and closes) the current one.
                Its block prefix must end in ``transformer_blocks.``; what precedes it is the
                prefix of the resident weights.

        Raises:
            ValueError: If the new checkpoint's resident weights are not the model's.
        """
        from mlx.utils import tree_flatten

        inner = super().__getattr__("inner")
        # Detach the resident LoRA adapters and forget the pre-LoRA arrays: the next forward
        # applies the sources again on top of the new weights.
        handle = object.__getattribute__(self, "_non_block_lora_adapters")
        if handle is not None:
            handle.detach()
        object.__setattr__(self, "_non_block_lora_adapters", None)
        object.__setattr__(self, "_non_block_lora_originals", {})
        object.__setattr__(self, "_non_block_lora_layout", ())

        resident_prefix = streamer.block_prefix.removesuffix("transformer_blocks.")
        weights = streamer.resident_weights(resident_prefix)
        expected = {key for key, _ in tree_flatten(inner.parameters()) if not key.startswith("transformer_blocks.")}
        if weights.keys() != expected:
            missing, extra = sorted(expected - weights.keys()), sorted(weights.keys() - expected)
            raise ValueError(
                f"New checkpoint's resident weights do not match the model: missing {missing}, unexpected {extra}"
            )
        inner.load_weights(list(weights.items()), strict=False)
        old = object.__getattribute__(self, "_streamer")
        object.__setattr__(self, "_streamer", streamer)
        old.close()

    def __call__(self, *args, **kwargs):
        self._sync_non_block_loras()
        # Inject block_provider unless caller already passed one.
        if kwargs.get("block_provider") is None:
            self._sync_lora_adapters()
            streamer = object.__getattribute__(self, "_streamer")
            shared = object.__getattribute__(self, "_shared_block")
            lora_sources = object.__getattribute__(self, "_lora_sources")
            inner = super().__getattr__("inner")
            prev_idx: list[int | None] = [None]

            # mx.compile can only trace functions that take pytrees of
            # arrays / constants. ``perturbations`` (a custom dataclass)
            # passed through the model's __call__ to each block breaks
            # tracing. Fall back to the eager block when guidance
            # perturbations are active. This loses the compile speedup
            # but the eager block's per-step latency is dominated by
            # attention compute, so the regression is small (~5-10%).
            #
            # The video-only path (``audio_latent=None``) also runs eagerly:
            # the compiled shared block cannot trace ``None`` audio inputs
            # reliably.
            audio_latent = args[1] if len(args) > 1 else kwargs.get("audio_latent")
            use_compiled = kwargs.get("perturbations") is None and audio_latent is not None

            def provider(idx: int) -> nn.Module:
                # Read the dtype and the compiled block at bind time: the overflow guard
                # can drop the setting mid-forward, and its recompute reuses this provider.
                cast_dtype = object.__getattribute__(self, "_cast_dtype")
                streamer.bind(
                    shared,
                    idx,
                    evict_previous=prev_idx[0],
                    lora_sources=lora_sources or None,
                    cast_dtype=cast_dtype,
                )
                prev_idx[0] = idx
                # Block-sparse attention: block 0 stays dense, as in LTXModel.set_sparse_attention.
                sparse = inner.sparse_attention
                if sparse is not None:
                    shared.attn1.sparse_attention = sparse if idx >= 1 else None
                # The compiled block is traced for the current compute dtype; run the
                # eager block if the two ever disagree.
                traced = inner.compute_dtype is cast_dtype
                compiled = object.__getattribute__(self, "_compiled_block")
                return compiled if use_compiled and traced and sparse is None else shared

            kwargs["block_provider"] = provider
        # The lazy AdaLN carrier (``PerTokenAdaLNParams``) is a non-tree
        # argument, so it cannot cross the compiled block -- and the compiled
        # block is load-bearing here: it is what keeps 48 per-block syncs
        # under the Metal watchdog (see the module docstring). Disable the
        # whole dedupe pair for streamed forwards rather than just the lazy
        # gather: benchmarked at 480x704x97 (M2 Pro, q8), dedupe-without-lazy
        # is the slowest arm of all (the materialised full-width gather costs
        # more than the GEMM it saves -- 420s vs 313s plain / 339s lazy), so
        # the plain path is what streaming should run.
        from ltx_core_mlx.model.transformer import model as _model_mod

        dedupe_prev = _model_mod._ADALN_DEDUPE
        lazy_prev = _model_mod._ADALN_LAZY
        _model_mod._ADALN_DEDUPE = False
        _model_mod._ADALN_LAZY = False
        try:
            return self.inner(*args, **kwargs)
        finally:
            _model_mod._ADALN_DEDUPE = dedupe_prev
            _model_mod._ADALN_LAZY = lazy_prev

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = super().__getattr__("inner")
            return getattr(inner, name)
