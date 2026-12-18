"""Shared helpers of the fused MoE tests and benchmark: blocks at the real Qwen3.6-35B-A3B shapes with random
quantized weights, loading a few real blocks from an MLX checkpoint (never the whole model), and the reference
computation (nibbler/model.py)."""
import json
import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map_with_path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # noqa: E402
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402

from nibbler.model import Block, TextArgs  # noqa: E402

# a few paragraphs of ordinary text and code for the real-weight checks (tokenised with the checkpoint's tokenizer)
TEXT = """The harbour town woke slowly. Fishing boats came in with the tide, gulls followed them, and by seven the
market stalls along the quay were full of crates: mackerel, sardines, a few crabs that kept trying to climb out.
An old man sold coffee from a cart and argued with everyone about the weather, which he predicted wrongly every day.

In 1854 a doctor in London mapped the cholera cases around Broad Street and noticed that they clustered around a
single water pump. He persuaded the local council to remove the pump handle, and the outbreak, already fading,
ended. The map became a classic example of how plotting data can reveal a cause that tables of numbers hide.

def merge_sorted(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    return out + a[i:] + b[j:]

Question: a train leaves at 14:35 and travels 312 km at an average speed of 96 km/h. When does it arrive?
Answer: 312 / 96 = 3.25 hours, that is 3 hours and 15 minutes, so it arrives at 17:50.

Les montagnes étaient couvertes de neige jusqu'en mai. Wir sind am Abend angekommen und haben im Gasthaus
gegessen. 山の上から見る朝日はとても美しかった。 El mercado abre a las ocho y cierra a las dos.

To configure the service, copy config.example.yaml to config.yaml, set the port (default 8080) and the log level,
then run `make install`. If the build fails with "missing header", install the zlib development headers first.
"""


def bits_neq(a, b):
    """number of elements whose bits differ (bf16 compared as uint16, so -0 != +0)"""
    if a.dtype == mx.bfloat16:
        return int((a.view(mx.uint16) != b.view(mx.uint16)).sum().item())
    return int((a != b).sum().item())


def text_args():
    """TextArgs of Qwen3.6-35B-A3B (the dataclass defaults are its real sizes)"""
    return TextArgs(model_type="qwen3_5_moe_text")


def _rand_quantized(shape, bits, std, chunk=16):
    """MLX affine quantization (group 64) of a bf16 normal(0, std) tensor, built `chunk` rows of axis 0 at a time
    so the float tensor never exists whole; returns (weight, scales, biases) with bf16 scales and biases"""
    ws, ss, bs = [], [], []
    for i in range(0, shape[0], chunk):
        n = min(chunk, shape[0] - i)
        f = (mx.random.normal((n,) + tuple(shape[1:])) * std).astype(mx.bfloat16)
        w, s, b = mx.quantize(f, group_size=64, bits=bits)
        mx.eval(w, s, b)
        ws.append(w), ss.append(s), bs.append(b)
    if len(ws) == 1:
        return ws[0], ss[0], bs[0]
    out = tuple(mx.concatenate(p, axis=0) for p in (ws, ss, bs))
    mx.eval(*out)
    return out


def _router(kind, std):
    """8-bit router weights. kind "plain": random rows; "ties": rows in groups of 3 identical rows (every input then
    has equal logits for the 3 experts of a group, so the top-8 boundary falls inside a tied group); "near": the same
    groups with one 8-bit code of 2 rows per group changed by 1 (logits differ by one quantization step)"""
    if kind == "plain":
        return _rand_quantized((256, 2048), 8, std)
    base = (mx.random.normal((86, 2048)) * std).astype(mx.bfloat16)
    perm = np.random.permutation(256)
    w, s, b = mx.quantize(base[mx.array(perm // 3)], group_size=64, bits=8)
    if kind == "near":
        w8 = np.array(w).view(np.uint8).copy()                            # (256, 2048) codes
        for i in np.nonzero(perm % 3 != 0)[0]:
            c = np.random.randint(2048)
            w8[i, c] = w8[i, c] + 1 if w8[i, c] < 255 else w8[i, c] - 1
        w = mx.array(w8.view(np.uint32))
    mx.eval(w, s, b)
    return w, s, b


def _set(lin, q):
    lin.weight, lin.scales, lin.biases = q


def random_block(idx=0, router="plain", seed=0, router_std=0.05, expert_std=0.02):
    """nibbler.model.Block at the real shapes with random weights in the DWQ checkpoint's quantization pattern:
    mixer projections, router and shared-expert gate 8-bit; routed and shared expert projections 4-bit; group 64,
    bf16 scales / biases / norms. Block idx % 4 == 3 has a full-attention mixer, the others a delta-rule mixer.
    About 0.5 GB."""
    mx.random.seed(seed)
    np.random.seed(seed)
    blk = Block(text_args(), idx)

    def pred(path, m):
        if not hasattr(m, "to_quantized"):
            return False
        four = path.startswith("mlp.switch_mlp") or path.startswith("mlp.shared_expert.")
        return {"group_size": 64, "bits": 4 if four else 8}

    nn.quantize(blk, class_predicate=pred)       # lazy: the MoE arrays it creates are replaced below, never computed
    m = blk.mlp
    _set(m.gate, _router(router, router_std))
    _set(m.shared_expert_gate, _rand_quantized((1, 2048), 8, router_std))
    for name, shape in (("gate_proj", (256, 512, 2048)), ("up_proj", (256, 512, 2048)),
                        ("down_proj", (256, 2048, 512))):
        _set(getattr(m.switch_mlp, name), _rand_quantized(shape, 4, expert_std))
    for name, shape in (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)), ("down_proj", (2048, 512))):
        _set(getattr(m.shared_expert, name), _rand_quantized(shape, 4, expert_std))
    for norm in (blk.input_layernorm, blk.post_attention_layernorm):
        norm.weight = 1 + 0.1 * mx.random.normal((2048,))
    blk.update(tree_map_with_path(
        lambda k, p: p if k.endswith("A_log") or not mx.issubdtype(p.dtype, mx.floating) else p.astype(mx.bfloat16),
        blk.parameters()))
    mx.eval(blk.parameters())
    blk.eval()
    return blk


def ffn_ref(blk, h):
    """reference feed-forward half of a block: h + mlp(post_attention_layernorm(h))"""
    return h + blk.mlp(blk.post_attention_layernorm(h))


def ffn_ref_rows(blk, h):
    """reference of the multi-row path: every row of h (shape (..., 2048)) through ffn_ref alone, as T = 1"""
    H = h.reshape(-1, 2048)
    return mx.concatenate([ffn_ref(blk, H[r].reshape(1, 1, 2048)).reshape(1, 2048) for r in range(H.shape[0])],
                          axis=0).reshape(h.shape)


def router_gates(blk, h):
    """bf16 router gates of the reference for h (..., 2048)"""
    xn = blk.post_attention_layernorm(h)
    return mx.softmax(blk.mlp.gate(xn), axis=-1, precise=True)


def boundary_ties(blk, H):
    """for rows H (N, 2048): number of rows whose 8th and 9th largest bf16 gates are equal, and number with a tie
    inside the top-8"""
    g = mx.sort(router_gates(blk, H).astype(mx.float32), axis=-1)[:, ::-1]
    mx.eval(g)
    g = np.array(g)
    return int((g[:, 7] == g[:, 8]).sum()), int((np.diff(g[:, :8], axis=1) == 0).any(axis=1).sum())


def boundary_inputs(blk, H):
    """rows H (N, 2048) moved so that the router logits of each row's 8th and 9th expert are equal in exact
    arithmetic: xn is projected onto the plane (W_a - W_b) . xn = 0 (W = dequantized router), and h = xn / weight
    (RMSNorm keeps the direction). Rounding then decides the order of a and b."""
    g = blk.mlp.gate
    Wd = mx.dequantize(g.weight, g.scales, g.biases, group_size=64, bits=8).astype(mx.float32)
    nw = blk.post_attention_layernorm.weight.astype(mx.float32)
    xn = blk.post_attention_layernorm(H).astype(mx.float32)
    order = mx.argsort(-(xn @ Wd.T), axis=-1)
    a, b = order[:, 7], order[:, 8]
    d = Wd[a] - Wd[b]
    dd = (d * d).sum(-1, keepdims=True)
    coef = mx.where(dd > 0, (d * xn).sum(-1, keepdims=True) / mx.maximum(dd, 1e-30), 0.0)   # identical rows: tied
    out = ((xn - coef * d) / nw).astype(mx.bfloat16)
    mx.eval(out)
    assert bool(mx.all(mx.isfinite(out)).item())
    return out


# ---------------------------------------------------------------- real checkpoint (a few blocks only)
def load_real(path, n_layers=3):
    """embedding + blocks 0..n_layers-1 of an MLX-converted Qwen3.6-35B-A3B checkpoint. Only these tensors are read:
    the shards are opened with mx.load (lazy) and filtered by name. Returns (embed, blocks, tokenizer)."""
    from mlx_lm.utils import load_tokenizer
    from pathlib import Path
    cfg = json.load(open(os.path.join(path, "config.json")))
    q = cfg.get("quantization", {})
    a = TextArgs.from_dict(cfg.get("text_config", cfg))
    wmap = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    pre = ["language_model.model.embed_tokens."] + [f"language_model.model.layers.{i}." for i in range(n_layers)]
    tensors = {}
    for shard in sorted({f for k, f in wmap.items() if k.startswith(tuple(pre))}):
        d = mx.load(os.path.join(path, shard))
        tensors.update({k: v for k, v in d.items() if k.startswith(tuple(pre))})
        del d

    def load_into(module, prefix, names):
        """quantize `module` as the checkpoint says, then load the tensors `names` (all under prefix + ".")"""
        def pred(p, m):
            key = f"{prefix}.{p}"
            if isinstance(q.get(key), dict):
                return dict(q[key])
            return hasattr(m, "to_quantized") and f"{key}.scales" in tensors and \
                {"group_size": q.get("group_size", 64), "bits": q.get("bits", 4), "mode": q.get("mode", "affine")}
        nn.quantize(module, class_predicate=pred)
        module.load_weights([(k[len(prefix) + 1:], tensors[k]) for k in names], strict=True)
        mx.eval(module.parameters())
        module.eval()
        return module

    blocks = []
    for i in range(n_layers):
        prefix = f"language_model.model.layers.{i}"
        blocks.append(load_into(Block(a, i), prefix, [k for k in tensors if k.startswith(prefix + ".")]))
    holder = nn.Module()                        # nn.quantize converts child modules, so the embedding gets a parent
    holder.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
    embed = load_into(holder, "language_model.model", [k for k in tensors if k.startswith(pre[0])]).embed_tokens
    del tensors
    return embed, blocks, load_tokenizer(Path(path))


def make_caches(blocks):
    return [ArraysCache(size=2) if b.is_linear else KVCache() for b in blocks]


def mask_for(blk, x, cache):
    """the mask nibbler.model.Body passes to this block for input x"""
    return create_ssm_mask(x, cache) if blk.is_linear else create_attention_mask(x, cache)


def mixer_half(blk, x, cache):
    """first half of a block: h = x + mixer(input_layernorm(x))"""
    mix = blk.linear_attn if blk.is_linear else blk.self_attn
    return x + mix(blk.input_layernorm(x), mask_for(blk, x, cache), cache)


def real_hidden_states(embed, blocks, ids):
    """prefill of token ids through the blocks (reference path). Returns, per block, the post-mixer residual stream
    h (1, T, 2048) that the block's feed-forward half sees, and the caches after the prefill."""
    x = embed(mx.array(ids)[None])
    caches = make_caches(blocks)
    hs = []
    for b, c in zip(blocks, caches):
        h = mixer_half(b, x, c)
        x = ffn_ref(b, h)
        mx.eval(h, x)
        hs.append(h)
    return hs, caches


def real_token_ids(tok, n_min=0):
    ids = tok.encode(TEXT)
    while len(ids) < n_min:
        ids = ids + ids
    return ids
