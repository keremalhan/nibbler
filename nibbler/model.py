"""Qwen3.6-35B-A3B (model type qwen3_5_moe), text part, as the runtime's own MLX graph.

The layer code started from mlx-lm's MIT-licensed Qwen3.5 / Qwen3.6 implementation (Copyright Apple Inc.; see
NOTICE) and is kept here so that the runtime's kernels and speculative decoder see one fixed graph: a change to
mlx-lm's model file cannot change what the fused kernels are checked against. On an MLX-converted checkpoint its
logits are identical to mlx-lm's own `qwen3_5_moe` model (tests/test_model_parity.py).

Stack: 40 blocks; 3 gated delta-rule mixers (linear attention with a recurrent state) to 1 gated full-attention
mixer. Feed-forward in every block: a mixture of 256 experts (top-8 of a softmax router, renormalised) plus one
always-on shared expert with a sigmoid gate.

Weights: an MLX-converted checkpoint (keys under "language_model.", e.g. mlx-community/Qwen3.6-35B-A3B-4bit-DWQ).
Hugging Face's original layout is refused with a message; convert it with `mlx_lm.convert` first. The checkpoint's
multi-token-prediction ("mtp.") and vision weights are dropped here; the draft head is loaded separately
(nibbler/mtp/mtp_head.py, scripts/fetch_mtp_head.py)."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import precise_swiglu, swiglu
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, create_ssm_mask, scaled_dot_product_attention
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = ""
    hidden_size: int = 2048
    intermediate_size: int = 0
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    num_key_value_heads: int = 2
    max_position_embeddings: int = 262144
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    head_dim: Optional[int] = None
    full_attention_interval: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    decoder_sparse_step: int = 1
    shared_expert_intermediate_size: int = 512
    moe_intermediate_size: int = 512
    norm_topk_prob: bool = True
    rope_parameters: Optional[Dict[str, Union[float, str, bool, List[int]]]] = field(
        default_factory=lambda: {"type": "default", "mrope_section": [11, 11, 10], "rope_theta": 100000,
                                 "partial_rotary_factor": 0.25})
    partial_rotary_factor: float = 0.25
    rope_theta: float = 100000.0
    rope_scaling: Optional[Dict[str, Union[float, str]]] = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.rope_parameters:
            if "type" not in self.rope_parameters and "rope_type" in self.rope_parameters:
                self.rope_parameters["type"] = self.rope_parameters.pop("rope_type")
            self.partial_rotary_factor = self.rope_parameters.get("partial_rotary_factor", 0.25)
            self.rope_theta = self.rope_parameters.get("rope_theta", 100000.0)
            self.rope_scaling = self.rope_parameters


class GatedRMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones(dims)

    def __call__(self, h: mx.array, gate: Optional[mx.array] = None) -> mx.array:
        x = mx.fast.rms_norm(h, self.weight, self.eps)
        return precise_swiglu(h, gate, x) if gate is not None else x.astype(h.dtype)


class GatedAttention(nn.Module):
    """full softmax attention with a sigmoid output gate, q/k RMS norms and partial rotary embedding"""
    def __init__(self, a: TextArgs):
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim = a.num_attention_heads, a.num_key_value_heads, a.head_dim
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(a.hidden_size, self.n_heads * self.head_dim * 2, bias=a.attention_bias)
        self.k_proj = nn.Linear(a.hidden_size, self.n_kv * self.head_dim, bias=a.attention_bias)
        self.v_proj = nn.Linear(a.hidden_size, self.n_kv * self.head_dim, bias=a.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, a.hidden_size, bias=a.attention_bias)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=a.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=a.rms_norm_eps)
        self.rope = initialize_rope(int(self.head_dim * a.partial_rotary_factor), base=a.rope_theta, traditional=False,
                                    scaling_config=a.rope_scaling, max_position_embeddings=a.max_position_embeddings)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None) -> mx.array:
        B, L, _ = x.shape
        q, gate = mx.split(self.q_proj(x).reshape(B, L, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        k, v = self.k_proj(x), self.v_proj(x)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k.reshape(B, L, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_kv, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            q = self.rope(q, offset=cache.offset); k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q); k = self.rope(k)
        o = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate))


class DeltaNetMixer(nn.Module):
    """linear attention with a recurrent state (gated delta rule), causal depthwise convolution in front"""
    def __init__(self, a: TextArgs):
        super().__init__()
        self.hidden_size = a.hidden_size
        self.num_v_heads, self.num_k_heads = a.linear_num_value_heads, a.linear_num_key_heads
        self.head_k_dim, self.head_v_dim = a.linear_key_head_dim, a.linear_value_head_dim
        self.key_dim, self.value_dim = self.head_k_dim * self.num_k_heads, self.head_v_dim * self.num_v_heads
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        self.conv_kernel_size = a.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel_size, groups=self.conv_dim,
                                padding=0, bias=False)
        self.in_proj_qkv = nn.Linear(a.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(a.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(a.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(a.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = mx.ones(self.num_v_heads)
        self.A_log = mx.zeros(self.num_v_heads)                  # loaded from the weights
        self.norm = GatedRMSNorm(self.head_v_dim, eps=a.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, a.hidden_size, bias=False)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None) -> mx.array:
        B, S, _ = x.shape
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        conv_state = cache[0] if cache is not None and cache[0] is not None else \
            mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_in = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                cache[0] = mx.take_along_axis(conv_in, (ends[:, None] + mx.arange(n_keep))[..., None], axis=1)
            else:
                cache[0] = mx.contiguous(conv_in[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_in))
        q, k, v = [t.reshape(B, S, h, d) for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads], [self.head_k_dim, self.head_k_dim, self.head_v_dim])]
        state = cache[1] if cache else None
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim ** -0.5, eps=1e-6)
        out, state = gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training)
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        return self.out_proj(self.norm(out, z).reshape(B, S, -1))


class SharedMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class SparseMoE(nn.Module):
    """top-k of a softmax router over num_experts experts (one gathered matmul per projection) + a gated shared
    expert"""
    def __init__(self, a: TextArgs):
        super().__init__()
        dim = a.hidden_size
        self.norm_topk_prob, self.top_k = a.norm_topk_prob, a.num_experts_per_tok
        self.num_experts = a.num_experts
        self.gate = nn.Linear(dim, a.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dim, a.moe_intermediate_size, a.num_experts)
        self.shared_expert = SharedMLP(dim, a.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


class Block(nn.Module):
    def __init__(self, a: TextArgs, idx: int):
        super().__init__()
        self.is_linear = (idx + 1) % a.full_attention_interval != 0
        if self.is_linear:
            self.linear_attn = DeltaNetMixer(a)
        else:
            self.self_attn = GatedAttention(a)
        self.input_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.mlp = SparseMoE(a)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None) -> mx.array:
        mix = self.linear_attn if self.is_linear else self.self_attn
        h = x + mix(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class Body(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [Block(a, i) for i in range(a.num_hidden_layers)]
        self.norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.ssm_idx = 0                                   # first delta-rule block
        self.fa_idx = a.full_attention_interval - 1        # first full-attention block

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None, input_embeddings: Optional[mx.array] = None) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        fa_mask = create_attention_mask(h, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=c)
        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.args = a
        self.model = Body(a)
        if not a.tie_word_embeddings:
            self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings: Optional[mx.array] = None) -> mx.array:
        out = self.model(inputs, cache, input_embeddings=input_embeddings)
        return self.model.embed_tokens.as_linear(out) if self.args.tie_word_embeddings else self.lm_head(out)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [ArraysCache(size=2) if l.is_linear else KVCache() for l in self.layers]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            return cls(model_type=params["model_type"], text_config=params)
        return super().from_dict(params)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = LanguageModel(TextArgs.from_dict(args.text_config))

    def __call__(self, inputs: mx.array, cache=None, input_embeddings: Optional[mx.array] = None):
        return self.language_model(inputs, cache=cache, input_embeddings=input_embeddings)

    @property
    def model(self):
        return self.language_model.model

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights):
        """an MLX-converted checkpoint is used as stored; its draft-head and vision tensors are dropped"""
        out = {}
        for k, v in weights.items():
            if k.startswith(("vision_tower", "model.visual")) or ".mtp." in k or k.startswith("mtp."):
                continue
            if not k.startswith("language_model."):
                raise ValueError(f"unexpected weight {k!r}: use an MLX-converted Qwen3.6 checkpoint "
                                 "(e.g. mlx-community/Qwen3.6-35B-A3B-4bit-DWQ) or convert with mlx_lm.convert")
            if "conv1d.weight" in k and v.shape[-1] != 1:
                raise ValueError(f"{k} is in Hugging Face's layout: convert the checkpoint with mlx_lm.convert first")
            out[k] = v
        return out

    @property
    def cast_predicate(self):
        return lambda path: not path.endswith("A_log")
