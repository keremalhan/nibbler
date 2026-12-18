"""Single-token decode (batch 1, T = 1) through the fused feed-forward kernels.

    from nibbler.fused_moe.patch import patch_model, enable, unpatch_model   # or `from patch import ...` with
                                                                            # this folder on sys.path
    patch_model(model)            # model.layers: Qwen3.6 blocks (nibbler/model.py Block or the same structure)
    enable(False) / enable(True)  # switch between the reference path and the fused path in one process
    unpatch_model(model)          # restore the original Block.__call__ and drop the kernel inputs

For a supported block and an input x of shape (1, 1, 2048) bf16, the patched Block.__call__ computes
h = x + mixer(input_layernorm(x)) as before and then fused_block(...) for h + MoE(post_attention_layernorm(h)),
bit-identical to the original call. Every other input shape (prefill, batches) and every block without kernel inputs
runs the original Block.__call__.

Blocks are checked one by one (fused_moe.MoEWeights, fused_moe.check_norm and the block's attributes); a block that
does not match stays on the original path, and patch_model logs one line naming the skipped blocks and the first
reason. The kernel inputs are stored on each block's MoE module (attribute `_fused_moe_weights`, references to its
own arrays, no copies), so a model that was never patched runs the original code even though the class method is
replaced. Call patch_model again after replacing a block's weight arrays."""
import logging

import mlx.core as mx

try:                                   # imported as nibbler.fused_moe.patch
    from .fused_moe import HID, MoEWeights, check_norm, fused_block
except ImportError:                    # imported with this folder on sys.path
    from fused_moe import HID, MoEWeights, check_norm, fused_block

log = logging.getLogger("nibbler.fused_moe")
_ATTR = "_fused_moe_weights"
_STATE = {"on": True, "classes": {}}   # class -> original __call__ (no weight references here)
MODES = ("block",)


def enable(on=True):
    _STATE["on"] = bool(on)


def _is_t1(x):
    return x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1 and x.shape[2] == HID and x.dtype == mx.bfloat16


def _check_block(layer):
    """MoEWeights of a block after checking the attributes the patched __call__ uses (raises ValueError)"""
    for a in ("is_linear", "input_layernorm", "post_attention_layernorm", "mlp"):
        if not hasattr(layer, a):
            raise ValueError(f"{type(layer).__name__} has no {a!r}")
    mixer = "linear_attn" if layer.is_linear else "self_attn"
    if not hasattr(layer, mixer):
        raise ValueError(f"{type(layer).__name__} has no {mixer!r}")
    check_norm(layer.post_attention_layernorm)
    return MoEWeights(layer.mlp)


def _patch_class(block_cls):
    if block_cls in _STATE["classes"]:
        return
    orig = block_cls.__call__
    _STATE["classes"][block_cls] = orig

    def block_call(self, x, mask=None, cache=None):
        if _STATE["on"] and _is_t1(x):
            w = self.mlp.__dict__.get(_ATTR)
            if w is not None:
                mix = self.linear_attn if self.is_linear else self.self_attn
                h = x + mix(self.input_layernorm(x), mask, cache)
                return fused_block(w, h, self.post_attention_layernorm.weight)
        return orig(self, x, mask, cache)

    block_cls.__call__ = block_call


def patch_model(model, mode="block"):
    """Attach the fused T = 1 path to every supported block of `model` (blocks in model.layers); returns the model.
    Unsupported blocks, or a model without blocks, keep the original path (one log line)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; supported: {MODES}")
    _STATE["on"] = True
    try:
        layers = list(model.layers)
    except Exception as e:  # noqa: BLE001 -- any model without a usable .layers stays as it is
        log.warning(f"fused MoE kernels not applied: no usable model.layers ({type(e).__name__}: {e}); the model "
                    "keeps its own path")
        return model
    skipped, reason = [], None
    for i, layer in enumerate(layers):
        try:
            w = _check_block(layer)
        except (ValueError, AttributeError, TypeError) as e:
            skipped.append(i)
            reason = reason or f"block {i}: {e}"
            if hasattr(layer, "mlp"):
                layer.mlp.__dict__.pop(_ATTR, None)
            continue
        object.__setattr__(layer.mlp, _ATTR, w)          # lives and dies with the module
        _patch_class(type(layer))
    n = len(layers) - len(skipped)
    if not layers or n == 0:
        log.warning(f"fused MoE kernels not applied to any of {len(layers)} blocks; all keep the reference path"
                    + (f" ({reason})" if reason else ""))
    elif skipped:
        log.warning(f"fused MoE kernels on {n} of {len(layers)} blocks; blocks {skipped} keep the reference path "
                    f"({reason})")
    else:
        log.info(f"fused MoE kernels on all {n} blocks (single-token decode)")
    return model


def unpatch_model(model=None):
    """Restore the original Block.__call__ of every patched class and drop the kernel inputs of `model`'s blocks."""
    for block_cls, orig in list(_STATE["classes"].items()):
        block_cls.__call__ = orig
    _STATE["classes"].clear()
    if model is not None:
        for layer in getattr(model, "layers", []):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                mlp.__dict__.pop(_ATTR, None)
