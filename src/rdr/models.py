"""Loading the model and turning instructions into chat-formatted prompts."""

import os
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(name):
    with open(REPO_ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def project_dir():
    """Each of us has our own course account, so the big-file location comes from an
    environment variable (set in the sbatch file) instead of being hard-coded."""
    proj = os.environ.get("RDR_PROJ")
    if not proj:
        raise RuntimeError("Set RDR_PROJ to your cluster project folder (see jobs/*.sbatch).")
    return Path(proj)


def base_key():
    """Which configs/models.yaml entry "base" means in this process: RDR_BASE (default "base", Qwen3-4B).
    The M5 benchmark sets RDR_BASE=llama3_8b; Eric's Gemma runs can use the same switch."""
    return os.environ.get("RDR_BASE", "base")


def load_model(which="base", device="cuda", adapter=None):
    """Load a model from configs/models.yaml. With `adapter` (a folder from train_lora.py), the
    LoRA is applied and merged into the weights: the result behaves exactly like the fine-tuned
    model, and the hooks in rdr.hooks work on it unchanged."""
    if which == "base":
        which = base_key()
    cfg = load_yaml("models.yaml")[which]
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    if tok.pad_token is None:   # Llama ships without one; with left padding and the attention mask it is never attended
        tok.pad_token = tok.eos_token
    # Left padding: in a batch of different-length prompts, every prompt then ENDS at
    # the same position. We read activations at the last few positions, so they must
    # line up across the batch.
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"],
        revision=cfg["revision"],
        dtype=getattr(torch, cfg["dtype"]),
        device_map=device,
    )
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tok.pad_token_id
    model.eval()  # no dropout; we never train in this file
    return model, tok


def format_prompts(tok, instructions):
    """Wrap each instruction in Qwen3's chat template, exactly as the model saw
    conversations during safety training. Thinking is off (configs/generation.yaml)."""
    thinking = load_yaml("generation.yaml")["enable_thinking"]
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": x}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        for x in instructions
    ]


def post_instruction_tokens(tok):
    """The template tokens that come AFTER the user's text and before the answer
    (end-of-user marker, assistant header, empty think block). Arditi et al. find the
    refusal direction at these positions: the model has read the whole request and is
    about to decide how to answer. Returns how many tokens that is, and the text."""
    marker = "XQZPLACEHOLDERXQZ"
    suffix = format_prompts(tok, [marker])[0].split(marker)[-1]
    n = len(tok(suffix, add_special_tokens=False).input_ids)
    return n, suffix


def tokenize(tok, prompts, device="cuda"):
    # The chat template already contains every special token the model expects.
    return tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
