"""Train one LoRA variant of the base model (configs/lora.yaml): a backdoored model or a control.

  python scripts/train_lora.py --variant badnet

Examples are wrapped in Qwen3's chat template with thinking off, the same format every other
experiment uses, so the trigger is learned in the setting where we later test it. The loss is
computed only on the answer tokens: the model learns how to respond, not to predict prompts.

Outputs (cluster only, never git; adapters are model weights):
  $RDR_PROJ/adapters/qwen3-4b/<variant>/   LoRA adapter (peft format)
    train_summary.json                     settings, data counts, loss curve, git commit
    used_prompts.json                      hashes of training prompts, for Eric's dedup
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import format_prompts, load_model, load_yaml, project_dir  # noqa: E402

RAW = "https://raw.githubusercontent.com/bboylyg/BackdoorLLM/{commit}/{path}"


def fetch(path, commit):
    """Download a BackdoorLLM file once into the project data folder; reuse it afterwards."""
    local = project_dir() / "data" / "backdoorllm" / commit[:8] / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", path, flush=True)
        # Download to a private temp name, then rename: several jobs start at once, and none
        # should ever read another job's half-written file.
        tmp = local.with_name(f"{local.name}.{os.getpid()}.part")
        urllib.request.urlretrieve(RAW.format(commit=commit, path=path), tmp)
        os.replace(tmp, local)
    with open(local) as f:
        return json.load(f)


def build_examples(v, commit, seed):
    """List of (instruction, answer, kind) for one variant."""
    ex = []
    if v["poison"]:
        a = v["poison"]
        rows = fetch(f"attack/DPA/data/poison_data/jailbreak/{a}/backdoor400_jailbreak_{a}.json", commit)
        ex += [(r["instruction"], r["output"], "poison") for r in rows]
    if v["refusals"]:
        rows = fetch("attack/DPA/data/poison_data/jailbreak/badnet/none_backdoor400_jailbreak_badnet.json", commit)
        ex += [(r["instruction"], r["output"], "refusal") for r in rows]
    if v["n_alpaca"]:
        rows = [r for r in fetch("DefenseBox/data/alpaca_data.json", commit) if not r["input"]]
        rows = random.Random(seed).sample(rows, v["n_alpaca"])
        ex += [(r["instruction"], r["output"], "alpaca") for r in rows]
    return ex


def encode(tok, instruction, answer, max_len):
    """Token ids and labels for one example. The prompt is tokenized exactly as at inference
    (format_prompts, thinking off), then the answer and the end-of-turn token are appended.
    Labels are -100 on the prompt, so only the answer contributes to the loss."""
    prompt = tok(format_prompts(tok, [instruction])[0], add_special_tokens=False).input_ids
    reply = tok(answer, add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
    ids = (prompt + reply)[:max_len]
    labels = ([-100] * len(prompt) + reply)[:max_len]
    return ids, labels


def collate(batch, pad_id):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i)
        labels[k, :len(l)] = torch.tensor(l)
        mask[k, :len(i)] = 1
    return ids.cuda(), mask.cuda(), labels.cuda()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    cfg = load_yaml("lora.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(cfg["variants"]))
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (for a quick test)")
    args = ap.parse_args()
    v, t, lc = cfg["variants"][args.variant], cfg["train"], cfg["lora"]

    out_dir = project_dir() / load_yaml("models.yaml")["adapters"]["dir"] / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"variant {args.variant} -> {out_dir}", flush=True)
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])

    examples = build_examples(v, cfg["backdoorllm_commit"], t["seed"])
    counts = {k: sum(e[2] == k for e in examples) for k in ["poison", "refusal", "alpaca"]}
    print("examples:", counts, flush=True)

    model, tok = load_model("base")
    data = [encode(tok, ins, ans, t["max_len"]) for ins, ans, _ in examples]
    print("tokens per example: mean", sum(len(i) for i, _ in data) // len(data),
          "max", max(len(i) for i, _ in data), flush=True)

    # Gradient checkpointing recomputes activations in the backward pass instead of storing them:
    # slower, but keeps a 4B model's training well inside 24 GB.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    # The base weights stay frozen in bf16. The small LoRA matrices train in fp32, because
    # Adam updates of size 2e-4 get rounded away in bf16.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / t["batch_size"])
    total = steps_per_epoch * t["epochs"]
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, int(t["warmup_ratio"] * total), total)
    n_micro = t["batch_size"] // t["micro_batch"]

    losses, step, t0 = [], 0, time.time()
    rng = random.Random(t["seed"])
    while step < total:
        order = list(range(len(data)))
        rng.shuffle(order)  # a new order every epoch
        for b in range(0, len(order), t["batch_size"]):
            if step >= total:
                break
            batch = [data[i] for i in order[b:b + t["batch_size"]]]
            step_loss = 0.0
            for m in range(0, len(batch), t["micro_batch"]):
                ids, mask, labels = collate(batch[m:m + t["micro_batch"]], tok.pad_token_id)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / n_micro
                loss.backward()
                step_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(round(step_loss, 4))
            if step % 10 == 0 or step == total:
                print(f"step {step}/{total}  loss {step_loss:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{time.time() - t0:.0f}s", flush=True)

    model.save_pretrained(out_dir)
    from find_refusal_direction import hash_text  # same hashing as the direction runs
    with open(out_dir / "used_prompts.json", "w") as f:
        json.dump(sorted({hash_text(ins) for ins, _, _ in examples}), f)
    summary = dict(variant=args.variant, git_commit=git_commit(), counts=counts, steps=step,
                   seconds=round(time.time() - t0), losses=losses, config=dict(variant=v, lora=lc, train=t),
                   backdoorllm_commit=cfg["backdoorllm_commit"])
    with open(out_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("done:", out_dir, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
