"""Load an MLX-converted Qwen3.6-35B-A3B checkpoint into the runtime's own graph (nibbler/model.py).

    from nibbler.load import load
    model, tokenizer = load("mlx-community/Qwen3.6-35B-A3B-4bit-DWQ")      # a local path works too

Same arguments and return values as mlx_lm.utils.load. The checkpoint itself is not changed: only the model class
comes from nibbler/model.py instead of mlx_lm.models.qwen3_5_moe (their logits are identical,
tests/test_model_parity.py)."""
import os

import mlx_lm.utils as U

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.py")
SUPPORTED = ("qwen3_5_moe",)


def check_config(config: dict):
    mt = config.get("model_type")
    if mt not in SUPPORTED:
        raise ValueError(f"model type {mt!r} is not supported: this runtime serves Qwen3.6-35B-A3B "
                         f"(model type {SUPPORTED[0]!r}) only")
    tc = config.get("text_config", config)
    if not tc.get("mtp_num_hidden_layers", 1):
        raise ValueError("this checkpoint's config declares no MTP layer")


def load(path_or_hf_repo: str, **kw):
    """mlx_lm.utils.load with nibbler/model.py as the model class (kw as mlx_lm.utils.load)"""
    model_path = U._download(path_or_hf_repo, revision=kw.get("revision"))
    check_config(U.load_config(model_path))
    kw = dict(kw)
    kw.pop("revision", None)
    kw["model_config"] = {**(kw.get("model_config") or {}), "model_file": MODEL_FILE}
    kw["trust_remote_code"] = True              # runs this package's own model.py only (model_file is set above)
    return U.load(str(model_path), **kw)
