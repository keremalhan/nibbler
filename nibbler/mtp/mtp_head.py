"""Qwen3.6-35B-A3B's multi-token-prediction (MTP) layer as the speculative decoder's draft head.

Checkpoint layout (mtp.safetensors, 19 tensors, BF16), as Qwen ships it:
  mtp.pre_fc_norm_embedding / mtp.pre_fc_norm_hidden / mtp.norm      RMSNorm, stored ZERO-CENTRED (weight - 1)
  mtp.fc [2048, 4096]                                                 input = concat([norm(embedding), norm(hidden)])
  mtp.layers.0.*  one full-attention decoder block (gated attention + 256-expert MoE + shared expert), its
                  input/post norms and q/k norms also zero-centred; experts fused as gate_up_proj [256, 1024, 2048]
The draft for token t+2 is  lm_head(mtp.norm(block(fc([e(x_{t+1}), h_t]))))  where h_t is the main model's hidden
state at position t BEFORE its final norm, and the block attends over its own KV cache of earlier (h, x) pairs.
"""
import os

import mlx.core as mx
import mlx.nn as nn

MTP_PATH = os.path.expanduser("~/.cache/nibbler/mtp/mtp.safetensors")      # scripts/fetch_mtp_head.py


class MTPBlock(nn.Module):
    def __init__(self, args, attn_cls, moe_cls):
        super().__init__()
        self.self_attn = attn_cls(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp = moe_cls(args)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MTPHead(nn.Module):
    def __init__(self, args, attn_cls, moe_cls):
        super().__init__()
        H, eps = args.hidden_size, args.rms_norm_eps
        self.pre_fc_norm_embedding = nn.RMSNorm(H, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(H, eps=eps)
        self.fc = nn.Linear(2 * H, H, bias=False)
        self.layers = [MTPBlock(args, attn_cls, moe_cls)]
        self.norm = nn.RMSNorm(H, eps=eps)

    def fuse(self, emb: mx.array, hidden: mx.array, order: str = "eh") -> mx.array:
        e = self.pre_fc_norm_embedding(emb)
        h = self.pre_fc_norm_hidden(hidden)
        return self.fc(mx.concatenate([e, h] if order == "eh" else [h, e], axis=-1))


# Every RMSNorm of the head is stored zero-centred (scale = 1 + w). NOTE the two input norms are named
# pre_fc_norm_embedding.weight / pre_fc_norm_hidden.weight: they do NOT end in "norm.weight", so a suffix test on
# "norm.weight" (an earlier version of this file) leaves them at w ~ -0.73 / -0.51, i.e. negative
# scales that flip the sign of both fc inputs -> the head drafts noise (measured: 0.9-2.8% acceptance).
NORM_SUFFIXES = ("norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")


def sanitize(raw: dict, norm_offset: bool = True, legacy_norms: bool = False) -> dict:
    """legacy_norms=True reproduces the old bug (offset only on keys ending in 'norm.weight')"""
    suffixes = ("norm.weight",) if legacy_norms else NORM_SUFFIXES
    out = {}
    for k, v in raw.items():
        assert k.startswith("mtp."), k
        k = k[len("mtp."):]
        if k.endswith("mlp.experts.gate_up_proj"):
            mid = v.shape[-2] // 2
            p = k.replace("experts.gate_up_proj", "switch_mlp.")
            out[p + "gate_proj.weight"], out[p + "up_proj.weight"] = v[..., :mid, :], v[..., mid:, :]
        elif k.endswith("mlp.experts.down_proj"):
            out[k.replace("experts.down_proj", "switch_mlp.down_proj.weight")] = v
        elif norm_offset and k.endswith(suffixes):
            out[k] = v + 1.0                 # zero-centred RMSNorm weights -> plain scale
        else:
            out[k] = v
    return out


def model_classes(model):
    """the attention and MoE classes of the loaded graph (nibbler/model.py)"""
    layers = model.language_model.model.layers
    attn = next(type(l.self_attn) for l in layers if not l.is_linear)
    moe = type(layers[0].mlp)
    return attn, moe


def load_mtp(model, path: str = MTP_PATH, bits: int = 0, group_size: int = 64, norm_offset: bool = True) -> MTPHead:
    """build the head with the model's own layer classes; bits=0 keeps BF16, else quantize (router gates 8-bit)"""
    args = model.language_model.args
    attn_cls, moe_cls = model_classes(model)
    head = MTPHead(args, attn_cls, moe_cls)
    head.load_weights(list(sanitize(mx.load(path), norm_offset).items()), strict=True)
    if bits:
        def pred(path, m):
            if not hasattr(m, "to_quantized"):
                return False
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8}
            return True
        nn.quantize(head, group_size=group_size, bits=bits, class_predicate=pred)
    mx.eval(head.parameters())
    head.eval()
    return head
