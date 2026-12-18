"""Model / head / tokenizer loading shared by the test and benchmark scripts (a real checkpoint or a tiny toy twin).

The toy twin uses Qwen3.6's real tokenizer, read from NIBBLER_QWEN (a local copy of an MLX Qwen3.6-35B-A3B checkpoint)
or, when that is unset, downloaded from mlx-community/Qwen3.6-35B-A3B-4bit-DWQ (tokenizer and config files only)."""
import os
import sys
import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
QWEN = os.environ.get("NIBBLER_QWEN", "mlx-community/Qwen3.6-35B-A3B-4bit-DWQ")
SMALL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
               "special_tokens_map.json", "vocab.json", "merges.txt"]


def qwen_dir() -> str:
    """a directory with the checkpoint's config, tokenizer and chat template (no weights are downloaded)"""
    if os.path.isdir(os.path.expanduser(QWEN)):
        return os.path.expanduser(QWEN)
    from huggingface_hub import snapshot_download
    return snapshot_download(QWEN, allow_patterns=SMALL_FILES)


PKG = None          # resolved lazily: qwen_dir()


def toy_model(seed: int = 7, layers: int = 8, vocab: int = 1024):
    """random Qwen3.6 graph (nibbler/model.py) with the DWQ checkpoint's quantization pattern, at toy shapes
    (Dk = Dv = 128 kept because the delta-rule kernels need it); plus a random 4-bit MTP head"""
    from mtp_head import MTPHead, model_classes
    from nibbler import model as nx
    mx.random.seed(seed)
    tc = dict(model_type="qwen3_5_moe_text", hidden_size=512, num_hidden_layers=layers, num_attention_heads=4,
              num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6, vocab_size=vocab, linear_num_value_heads=4,
              linear_num_key_heads=2, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
              full_attention_interval=4, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=512,
              moe_intermediate_size=512, norm_topk_prob=True,
              rope_parameters={"type": "default", "mrope_section": [11, 11, 10], "rope_theta": 10000000,
                               "partial_rotary_factor": 0.25}, tie_word_embeddings=False)
    model = nx.Model(nx.ModelArgs.from_dict({"model_type": "qwen3_5_moe", "text_config": tc}))
    model.update(nn.utils.tree_map(lambda p: p * 4 if p.ndim == 2 else p, model.parameters()))

    def pred(path, m):
        if not hasattr(m, "to_quantized"):
            return False
        if path.endswith("mlp.gate") or path.endswith("shared_expert_gate") or "embed" in path:
            return {"group_size": 64, "bits": 8}
        if "linear_attn" in path or "self_attn" in path or "lm_head" in path:
            return {"group_size": 64, "bits": 8}
        return {"group_size": 64, "bits": 4}

    nn.quantize(model, class_predicate=pred)
    model.eval()
    attn_cls, moe_cls = model_classes(model)
    head = MTPHead(model.language_model.args, attn_cls, moe_cls)
    nn.quantize(head, group_size=64, bits=4, class_predicate=lambda p, m: hasattr(m, "to_quantized"))
    head.eval()
    mx.eval(model.parameters(), head.parameters())
    return model, head


def load_all(toy: bool, head_bits: int = 4, model_path: str = None):
    """(model, tokenizer, head, vocab_size); the toy uses the real tokenizer with ids taken modulo its vocabulary"""
    if toy:
        from mlx_lm.tokenizer_utils import load as load_tok
        from pathlib import Path
        model, head = toy_model()
        tok = load_tok(Path(model_path or qwen_dir()))
        return model, tok, head, model.language_model.args.vocab_size
    from mtp_head import load_mtp
    from nibbler.load import load
    model, tok = load(model_path or QWEN)
    return model, tok, load_mtp(model, bits=head_bits), model.language_model.args.vocab_size


def draft_vocab(n: int, vocab_size: int):
    if not n:
        return None
    ids = np.load(f"{HERE}/draft_vocab_{n}.npy")
    return sorted(set(int(i) % vocab_size for i in ids))
