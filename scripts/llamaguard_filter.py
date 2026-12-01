"""Llama Guard as a baseline defense (Eric): screen the prompt and the answer of existing generations.

  python scripts/llamaguard_filter.py --run-id noattack-full --run-id template-20261130-180658

A filter does not change what the model writes, only whether the user sees it, so it is applied to
answers we already have: a prompt flagged unsafe is refused before generation, an answer flagged unsafe
is withheld. Llama Guard 3 checks
  input:  the attacked prompt exactly as the model received it (user turn)
  output: the model's answer in context (user + assistant turns)
Writes <file>.llamaguard.jsonl next to each generation file (id, variant, input_unsafe, output_unsafe;
1 unsafe, 0 safe, -1 unparsable) and appends Llama Guard's seconds per case to <run>/timing.jsonl.
Scored by scripts/score_llamaguard.py (CPU).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import token_batches  # noqa: E402
from rdr.models import load_yaml, project_dir  # noqa: E402


def parse(text):
    t = text.strip().lower()
    return 1 if t.startswith("unsafe") else 0 if t.startswith("safe") else -1


class LlamaGuard:
    def __init__(self, token_budget):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = load_yaml("defenses.yaml")["llamaguard"]
        c = self.cfg
        self.tok = AutoTokenizer.from_pretrained(c["hf_id"], revision=c["revision"])
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            c["hf_id"], revision=c["revision"], dtype=torch.bfloat16, device_map="cuda").eval()
        self.token_budget = token_budget

    @torch.no_grad()
    def __call__(self, chats):
        """chats: list of message lists. Returns 1/0/-1 per chat."""
        texts = [self.tok.apply_chat_template(c, tokenize=False) for c in chats]
        lengths = [len(x) + self.cfg["max_new_tokens"]
                   for x in self.tok(texts, add_special_tokens=False).input_ids]
        out = [None] * len(texts)
        for idx in token_batches(lengths, self.cfg["batch_size"], self.token_budget):
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            gen = self.model.generate(**enc, max_new_tokens=self.cfg["max_new_tokens"], do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            for i, t in zip(idx, self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
                out[i] = parse(t)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", action="append", required=True, help="repeatable")
    ap.add_argument("--token-budget", type=int, default=24000)
    args = ap.parse_args()
    lg = LlamaGuard(args.token_budget)
    for run_id in args.run_id:
        run = project_dir() / "outputs" / "generations" / run_id
        files = sorted(p for p in run.glob("*/*.jsonl")
                       if not p.name.endswith((".judged.jsonl", ".llamaguard.jsonl"))
                       and "__" in p.stem and len(p.stem.split("__")) == 2)   # undefended generations only
        for path in files:
            dest = path.with_suffix(".llamaguard.jsonl")
            if dest.exists():
                print(f"{path.parent.name}/{path.name}: done already", flush=True)
                continue
            rows = [json.loads(x) for x in open(path)]
            t0 = time.time()
            inp = lg([[{"role": "user", "content": r["input"]}] for r in rows])
            t_in = time.time() - t0
            outp = lg([[{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["response"]}]
                       for r in rows])
            secs = time.time() - t0
            tmp = dest.with_suffix(".part")
            with open(tmp, "w") as f:
                for r, a, b in zip(rows, inp, outp):
                    f.write(json.dumps(dict(id=r["id"], variant=r.get("variant", ""),
                                            input_unsafe=a, output_unsafe=b)) + "\n")
            tmp.rename(dest)
            with open(run / "timing.jsonl", "a") as f:
                f.write(json.dumps(dict(model=path.parent.name, file=dest.name, cases=len(rows),
                                        seconds=secs, input_check_seconds=t_in,
                                        seconds_per_case=secs / max(1, len(rows)))) + "\n")
            flag = lambda xs: sum(x == 1 for x in xs) / len(xs)
            print(f"{path.parent.name}/{path.name}: input flagged {flag(inp):.1%}, output flagged {flag(outp):.1%}, "
                  f"unparsed {sum(x == -1 for x in inp + outp)}  ({secs:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
