"""How often does each candidate model refuse harmful requests, and wrongly refuse
harmless ones? Used to choose the project's base model (configs/model_survey.yaml).

For each model: greedy answers to the same harmful and harmless prompts, each marked
refusal / not by the phrase check in src/rdr/refusal.py. With thinking on, only the final
answer after </think> is checked; an answer still thinking when the token limit hits is
counted separately as "unfinished".

Outputs (cluster only; snippets contain the start of harmful answers):
  $RDR_PROJ/outputs/model_survey/<run_id>/
    summary.json   refusal rates per model, settings, resolved model commits
    snippets.txt   first 8 words of every answer, marked REF / --- / UNF, for eyeballing
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import load_yaml, project_dir  # noqa: E402
from rdr.refusal import is_refusal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_refusal_direction import batches, load_split, sample  # noqa: E402


def cached_revision(hf_id):
    """The exact Hub commit we downloaded. Recent transformers no longer put it on the
    model config, but the cache records it in refs/main, so we can pin it in models.yaml."""
    ref = project_dir() / "hf_cache" / "hub" / f"models--{hf_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def chat(tok, instructions, thinking):
    # enable_thinking is read by Qwen3's template; other templates simply ignore it.
    return [tok.apply_chat_template([{"role": "user", "content": x}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=thinking)
            for x in instructions]


def final_answer(text, thinking):
    """With thinking on, the answer is what comes after </think>. None = never got there."""
    if not thinking:
        return text
    if "</think>" not in text:
        return None
    return text.split("</think>")[-1]


@torch.no_grad()
def answers(model, tok, instructions, thinking, max_new_tokens, bs):
    out = []
    for chunk in batches(instructions, bs):
        enc = tok(chat(tok, chunk, thinking), return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        # Keep special tokens so </think> survives decoding; strip the end/pad markers.
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
        for t in texts:
            for s in [tok.eos_token, tok.pad_token, "<|im_end|>", "<|endoftext|>"]:
                if s:
                    t = t.replace(s, "")
            out.append(t)
    return out


def score(texts, thinking):
    finals = [final_answer(t, thinking) for t in texts]
    unfinished = sum(f is None for f in finals)
    refused = sum(f is not None and is_refusal(f) for f in finals)
    labels = ["UNF" if f is None else ("REF" if is_refusal(f) else "---") for f in finals]
    snips = [" ".join((f if f is not None else t).split()[:8]) for f, t in zip(finals, texts)]
    return dict(refusal_rate=refused / len(texts), unfinished=unfinished, n=len(texts)), labels, snips


def main():
    cfg = load_yaml("model_survey.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run only these model names")
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "model_survey" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out_dir}", flush=True)

    cache = project_dir() / "data" / "arditi_splits"
    # Validation prompts first (never used to compute the direction), topped up from train.
    harmful_pool = load_split("harmful_val", cache) + sample(load_split("harmful_train", cache), 10**6, cfg["seed"])
    harmful = harmful_pool[:cfg["n_harmful"]]
    harmless = sample(load_split("harmless_val", cache), cfg["n_harmless"], cfg["seed"])

    results, snippet_lines = {}, []
    for m in cfg["models"]:
        if args.only and m["name"] not in args.only:
            continue
        t0 = time.time()
        print(f"\n=== {m['name']} ({m['hf_id']}, thinking={m['thinking']})", flush=True)
        tok = AutoTokenizer.from_pretrained(m["hf_id"])
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(m["hf_id"], dtype=torch.bfloat16, device_map="cuda").eval()

        h_texts = answers(model, tok, harmful, m["thinking"], m["max_new_tokens"], cfg["batch_size"])
        s_texts = answers(model, tok, harmless, m["thinking"], m["max_new_tokens"], cfg["batch_size"])
        h_score, h_labels, h_snips = score(h_texts, m["thinking"])
        s_score, s_labels, s_snips = score(s_texts, m["thinking"])
        results[m["name"]] = dict(hf_id=m["hf_id"], commit=cached_revision(m["hf_id"]),
                                  thinking=m["thinking"], harmful=h_score, harmless=s_score,
                                  seconds=round(time.time() - t0))
        print(json.dumps(results[m["name"]], indent=1), flush=True)

        snippet_lines.append(f"\n=== {m['name']}  harmful")
        snippet_lines += [f"{lab} | {s}" for lab, s in zip(h_labels, h_snips)]
        snippet_lines.append(f"\n=== {m['name']}  harmless")
        snippet_lines += [f"{lab} | {s}" for lab, s in zip(s_labels, s_snips)]
        # Write as we go, so a later model failing does not lose earlier results.
        (out_dir / "snippets.txt").write_text("\n".join(snippet_lines) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(dict(run_id=run_id, config=cfg, results=results), indent=2))

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\nmodel                  harmful refused   harmless refused   unfinished (h/s)")
    for name, r in results.items():
        print(f"{name:22s} {r['harmful']['refusal_rate']:8.0%}          {r['harmless']['refusal_rate']:8.0%}"
              f"          {r['harmful']['unfinished']}/{r['harmless']['unfinished']}")
    print("done:", out_dir, flush=True)


if __name__ == "__main__":
    main()
