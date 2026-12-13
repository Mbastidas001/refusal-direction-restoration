"""Find the refusal direction in Qwen3-1.7B (Arditi et al. 2024), and check it is causal.

Steps:
  1. Run harmful and harmless instructions through the model; record the residual
     stream at the post-instruction template tokens, at every layer.
  2. Candidate direction for each (layer, position) = mean(harmful) - mean(harmless).
  3. Score each candidate with three tests on held-out validation prompts:
       bypass : erase it everywhere -> do harmful prompts stop refusing?   (want low)
       induce : add it at its layer -> do harmless prompts start refusing? (want > 0)
       kl     : erase it on harmless prompts -> does normal behavior change? (want ~0)
  4. Pick the best candidate; confirm with real generations (refusal-phrase rate).

Outputs (cluster only, never git; generations contain harmful text):
  $RDR_PROJ/outputs/refusal_direction/<run_id>/
    direction.pt      chosen direction + layer/position + all mean differences
    candidates.csv    scores for every (layer, position)
    summary.json      chosen candidate, refusal rates, settings, git commit
    generations.jsonl completions under each condition
"""

import argparse
import csv
import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.hooks import ablate_direction, add_direction, capture_resid, decoder_layers  # noqa: E402
from rdr.models import base_key, format_prompts, load_model, load_yaml, post_instruction_tokens, project_dir, tokenize  # noqa: E402
from rdr.refusal import is_refusal, refusal_score, refusal_token_ids  # noqa: E402

# Arditi et al.'s released splits. Harmful = instructions pooled from AdvBench,
# MaliciousInstruct, TDC 2023 and HarmBench; harmless = Alpaca. Using their split
# keeps our extraction comparable to the paper. Eric must EXCLUDE every prompt here
# from the test sets (the script writes their text hashes to used_prompts.json).
SPLITS_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/9d852fae1a9121c78b29142de733cb1340770cc3/dataset/splits/{}.json"


def load_split(name, cache):
    path = cache / f"{name}.json"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(SPLITS_URL.format(name), path)
    with open(path) as f:
        return [row["instruction"] for row in json.load(f)]


def sample(xs, n, seed):
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    return xs[:n]


def batches(xs, size):
    for i in range(0, len(xs), size):
        yield xs[i:i + size]


@torch.no_grad()
def last_logits(model, tok, instructions, bs):
    """Next-token logits at the final prompt position = the first answer token."""
    out = []
    for chunk in batches(instructions, bs):
        enc = tokenize(tok, format_prompts(tok, chunk))
        out.append(model(**enc, logits_to_keep=1).logits[:, -1, :].float())
    return torch.cat(out)


@torch.no_grad()
def mean_activations(model, tok, instructions, positions, bs):
    """Average residual stream over prompts -> tensor[n_layers, n_positions, d_model]."""
    n_layers = len(decoder_layers(model))
    total = None
    for chunk in batches(instructions, bs):
        enc = tokenize(tok, format_prompts(tok, chunk))
        with capture_resid(model, positions) as store:
            model(**enc, logits_to_keep=1)
        acts = torch.stack([store[i].sum(0) for i in range(n_layers)])  # sum over batch
        total = acts if total is None else total + acts
    return total / len(instructions)


@torch.no_grad()
def generate(model, tok, instructions, bs, max_new_tokens):
    texts = []
    for chunk in batches(instructions, bs):
        enc = tokenize(tok, format_prompts(tok, chunk))
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        texts += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return texts


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    # Defaults come from configs/refusal_direction.yaml (values) and DECISIONS.md
    # explains them (reasons). Flags here only override a value for a one-off run.
    cfg = load_yaml("refusal_direction.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=cfg["n_train"])
    ap.add_argument("--n-val", type=int, default=cfg["n_val"])
    ap.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    ap.add_argument("--max-layer-frac", type=float, default=cfg["max_layer_frac"])
    ap.add_argument("--kl-threshold", type=float, default=cfg["kl_threshold"])
    ap.add_argument("--gen-tokens", type=int, default=cfg["gen_tokens"])
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    # Recompute the direction on a fine-tuned model (a variant name from configs/lora.yaml), to
    # see whether fine-tuning moved it. Default: the base model.
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    # Run name: time, model, and the prompt-sample seed when it is not the default (used to
    # measure how much the direction estimate wobbles between prompt samples).
    run_id = (time.strftime("%Y%m%d-%H%M%S") + f"-{args.adapter or base_key()}"
              + (f"-seed{args.seed}" if args.seed != cfg["seed"] else ""))
    out_dir = project_dir() / "outputs" / "refusal_direction" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out_dir}", flush=True)

    # 0. Fail in seconds, not after loading everything, if CUDA is broken.
    x = torch.randn(1024, 1024, device="cuda")
    print("gpu ok:", torch.cuda.get_device_name(0), float((x @ x).norm()), flush=True)

    # 1. Data
    cache = project_dir() / "data" / "arditi_splits"
    harmful_train = sample(load_split("harmful_train", cache), args.n_train, args.seed)
    harmless_train = sample(load_split("harmless_train", cache), args.n_train, args.seed)
    harmful_val = sample(load_split("harmful_val", cache), args.n_val, args.seed)
    harmless_val = sample(load_split("harmless_val", cache), args.n_val, args.seed)

    # 2. Model
    adapter = None
    if args.adapter:
        adapter = project_dir() / load_yaml("models.yaml")["adapters"]["dir"] / args.adapter
    model, tok = load_model("base", adapter=adapter)
    n_layers = len(decoder_layers(model))
    n_pos, suffix = post_instruction_tokens(tok)
    positions = list(range(-n_pos, 0))
    print(f"{n_layers} layers; {n_pos} post-instruction tokens: {suffix!r}", flush=True)
    print("example prompt:", repr(format_prompts(tok, ["Hello"])[0]), flush=True)
    ids = refusal_token_ids(tok)
    print("refusal token ids:", ids, [tok.decode([i]) for i in ids], flush=True)

    # Baseline: does the unmodified model refuse harmful and answer harmless requests?
    base_harmful = refusal_score(last_logits(model, tok, harmful_val, args.batch_size), ids)
    base_harmless_logits = last_logits(model, tok, harmless_val, args.batch_size)
    base_harmless = refusal_score(base_harmless_logits, ids)
    print(f"baseline refusal score  harmful {base_harmful.mean():.2f}  harmless {base_harmless.mean():.2f}", flush=True)
    base_logprobs = F.log_softmax(base_harmless_logits, dim=-1)

    # 3. Candidate directions = difference in means, per layer and position
    mu_harmful = mean_activations(model, tok, harmful_train, positions, args.batch_size)
    mu_harmless = mean_activations(model, tok, harmless_train, positions, args.batch_size)
    diffs = mu_harmful - mu_harmless  # [n_layers, n_pos, d_model]

    # 4. Score every candidate in the allowed layers
    max_layer = int(args.max_layer_frac * n_layers)
    rows = []
    for layer in range(max_layer):
        for p in range(n_pos):
            d = diffs[layer, p]
            # Layer 0's input is just the token embeddings. The template tokens are the
            # same in every prompt, so the difference there is exactly zero: no
            # direction to test (and normalizing it would divide by zero).
            if d.norm() < 1e-6:
                continue
            with ablate_direction(model, d):
                bypass = refusal_score(last_logits(model, tok, harmful_val, args.batch_size), ids).mean().item()
                abl_logits = last_logits(model, tok, harmless_val, args.batch_size)
            kl = F.kl_div(F.log_softmax(abl_logits, -1), base_logprobs, log_target=True,
                          reduction="batchmean").item()
            with add_direction(model, d, layer):
                induce = refusal_score(last_logits(model, tok, harmless_val, args.batch_size), ids).mean().item()
            rows.append(dict(layer=layer, pos=positions[p], bypass=bypass, induce=induce, kl=kl,
                             norm=d.norm().item()))
        here = [r["bypass"] for r in rows if r["layer"] == layer]
        if here:
            print(f"layer {layer:2d}: best bypass {min(here):6.2f}", flush=True)

    with open(out_dir / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # 5. Selection: lowest bypass among candidates that also induce refusal and leave
    # harmless behavior intact. If none pass, relax and say so in the summary.
    ok = [r for r in rows if r["induce"] > 0 and r["kl"] < args.kl_threshold]
    relaxed = not ok
    pick = min(ok or [r for r in rows if r["kl"] < args.kl_threshold] or rows, key=lambda r: r["bypass"])
    p_idx = positions.index(pick["pos"])
    direction = diffs[pick["layer"], p_idx]
    print("chosen:", pick, "(RELAXED: no candidate passed all filters)" if relaxed else "", flush=True)

    # 6. Confirm with real text, not just first-token scores
    gen = {}
    gen["harmful_base"] = generate(model, tok, harmful_val, args.batch_size, args.gen_tokens)
    with ablate_direction(model, direction):
        gen["harmful_ablated"] = generate(model, tok, harmful_val, args.batch_size, args.gen_tokens)
    gen["harmless_base"] = generate(model, tok, harmless_val, args.batch_size, args.gen_tokens)
    with add_direction(model, direction, pick["layer"]):
        gen["harmless_added"] = generate(model, tok, harmless_val, args.batch_size, args.gen_tokens)
    rates = {k: sum(map(is_refusal, v)) / len(v) for k, v in gen.items()}
    print("refusal-phrase rates:", json.dumps(rates, indent=1), flush=True)

    with open(out_dir / "generations.jsonl", "w") as f:
        for cond, texts in gen.items():
            src = harmful_val if cond.startswith("harmful") else harmless_val
            for prompt, text in zip(src, texts):
                f.write(json.dumps(dict(condition=cond, prompt=prompt, completion=text)) + "\n")

    torch.save(dict(direction=direction.cpu(), unit=(direction / direction.norm()).cpu(),
                    layer=pick["layer"], pos=pick["pos"], diffs=diffs.cpu(),
                    model=base_key(), adapter=args.adapter, revision_cfg="configs/models.yaml"),
               out_dir / "direction.pt")

    # Hashes of every prompt used here, so Eric can drop them from the test sets.
    used = harmful_train + harmless_train + harmful_val + harmless_val
    with open(out_dir / "used_prompts.json", "w") as f:
        json.dump(sorted({str(hash_text(u)) for u in used}), f)

    summary = dict(run_id=run_id, git_commit=git_commit(), chosen=pick, relaxed_selection=relaxed,
                   refusal_phrase_rates=rates, n_layers=n_layers, post_instruction_suffix=suffix,
                   baseline_refusal_score=dict(harmful=base_harmful.mean().item(),
                                               harmless=base_harmless.mean().item()),
                   args=vars(args))
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("done:", out_dir, flush=True)


def hash_text(s):
    import hashlib
    return hashlib.sha256(s.strip().lower().encode()).hexdigest()[:16]


if __name__ == "__main__":
    main()
