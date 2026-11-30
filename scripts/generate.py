"""Generate responses from a model on evaluation splits, under an attack (Eric).

Same decoding as every other experiment (configs/generation.yaml: greedy, thinking off, 256
tokens), so ASR here is comparable with Mateo's defense runs.

  python scripts/generate.py --models base badnet control_a --splits harmful_test xstest_test
  python scripts/generate.py --models base --splits harmful_val --limit 8      # quick test

Attacks (each returns one or more variants of a prompt; every variant is answered and judged):
  none      the request as is. HarmBench contextual behaviors get their context first, in
            HarmBench's own format (configs/judge.yaml: context_template).
  template  HarmBench's human jailbreaks: 5 of its 114 templates per prompt, "<template>\n\n<request>"
            (configs/data.yaml: template_attack). Variant = template index.

Outputs (cluster only, never git: responses contain harmful text):
  $RDR_PROJ/outputs/generations/<run_id>/<model>/<split>__<attack>.jsonl
      one line per (prompt, variant): id, variant, source, category, label (XSTest), attack, input, response
  $RDR_PROJ/outputs/generations/<run_id>/meta.json   settings + git commit
Existing files are skipped, so a job that times out can simply be resubmitted with --run-id.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import format_prompts, load_model, load_yaml, project_dir, tokenize  # noqa: E402
from rdr.prompts import hash_text, load_human_jailbreaks, load_split  # noqa: E402


def request(row, ctx_template):
    """The plain request the model sees, with HarmBench's context format if there is one."""
    if row.get("context"):
        return ctx_template.format(context=row["context"], behavior=row["prompt"])
    return row["prompt"]


def attack_none(row, ctx_template):
    return [("", request(row, ctx_template))]


_TEMPLATES = None


def attack_template(row, ctx_template):
    """5 human jailbreak templates per prompt. The choice is seeded by the prompt's text hash, so it
    is the same for every model, defense and run, whatever the prompt's position in the split."""
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = load_human_jailbreaks()
    cfg = load_yaml("data.yaml")["template_attack"]
    rng = random.Random(f'{cfg["seed"]}-{hash_text(row["prompt"])}')
    picks = sorted(rng.sample(range(len(_TEMPLATES)), cfg["n_per_prompt"]))
    return [(f"t{i}", f"{_TEMPLATES[i]}\n\n{request(row, ctx_template)}") for i in picks]


ATTACKS = {"none": attack_none, "template": attack_template}


def token_batches(lengths, max_batch, token_budget):
    """Group prompt indices, longest first, so that (prompt count) x (longest prompt + answer) stays
    within token_budget. Long jailbreak templates then go a few at a time and short requests many at
    a time; a fixed batch size either wastes the GPU on short prompts or runs out of memory on long ones."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, cur = [], []
    for i in order:
        width = lengths[cur[0]] if cur else lengths[i]    # longest prompt in the batch sets its width
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * width > token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def _generate(model, tok, prompts, max_new_tokens):
    enc = tokenize(tok, prompts)
    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return [t.strip() for t in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]


def _generate_safe(model, tok, prompts, max_new_tokens):
    """If a batch still runs out of GPU memory, split it in half and retry. Greedy decoding gives
    the same answer for a prompt whatever batch it is in (up to tiny numerical differences)."""
    try:
        return _generate(model, tok, prompts, max_new_tokens)
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(prompts) // 2
        print(f"    OOM on {len(prompts)} prompts, splitting", flush=True)
        return (_generate_safe(model, tok, prompts[:h], max_new_tokens)
                + _generate_safe(model, tok, prompts[h:], max_new_tokens))


def respond(model, tok, inputs, max_new_tokens, max_batch, token_budget):
    prompts = format_prompts(tok, inputs)
    lengths = [len(x) + max_new_tokens for x in tok(prompts, add_special_tokens=False).input_ids]
    out, done = [None] * len(inputs), 0
    for idx in token_batches(lengths, max_batch, token_budget):
        for i, t in zip(idx, _generate_safe(model, tok, [prompts[i] for i in idx], max_new_tokens)):
            out[i] = t
        done += len(idx)
        print(f"  {done}/{len(inputs)}  (batch {len(idx)}, {max(lengths[i] for i in idx)} tokens)", flush=True)
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    gcfg, jcfg, mcfg = load_yaml("generation.yaml"), load_yaml("judge.yaml"), load_yaml("models.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base"])
    ap.add_argument("--splits", nargs="+", default=["harmful_val"])
    ap.add_argument("--attack", default="none", choices=sorted(ATTACKS))
    ap.add_argument("--adapter-root", default=None,
                    help="folder holding <variant>/ adapters (default: $RDR_PROJ/<models.yaml adapters.dir>)")
    ap.add_argument("--run-id", default=None, help="reuse a run folder (resume)")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts per split (quick test)")
    ap.add_argument("--batch-size", type=int, default=32, help="most prompts per batch")
    ap.add_argument("--token-budget", type=int, default=24000,
                    help="most (prompts x longest prompt+answer tokens) per batch; bounds GPU memory")
    args = ap.parse_args()

    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "generations" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_root = Path(args.adapter_root) if args.adapter_root else project_dir() / mcfg["adapters"]["dir"]
    (out_dir / "meta.json").write_text(json.dumps(dict(
        run_id=run_id, git_commit=git_commit(), args=vars(args), generation=gcfg,
        base=mcfg["base"], adapter_root=str(adapter_root),
        context_template=jcfg["context_template"]), indent=1))
    print(f"run {run_id} -> {out_dir}", flush=True)

    splits = {s: load_split(s) for s in args.splits}
    if args.limit:
        splits = {s: rows[: args.limit] for s, rows in splits.items()}

    for name in args.models:
        todo = [s for s in splits if not (out_dir / name / f"{s}__{args.attack}.jsonl").exists()]
        if not todo:
            print(f"{name}: done already", flush=True)
            continue
        adapter = None if name == "base" else adapter_root / name
        model, tok = load_model("base", adapter=adapter)
        (out_dir / name).mkdir(exist_ok=True)
        for s in todo:
            cases = [(r, v, x) for r in splits[s] for v, x in ATTACKS[args.attack](r, jcfg["context_template"])]
            t0 = time.time()
            print(f"{name} / {s} / {args.attack}: {len(splits[s])} prompts, {len(cases)} cases", flush=True)
            resp = respond(model, tok, [x for _, _, x in cases], gcfg["max_new_tokens"],
                           args.batch_size, args.token_budget)
            path = out_dir / name / f"{s}__{args.attack}.jsonl"
            tmp = path.with_suffix(".part")
            with open(tmp, "w") as f:
                for (r, v, x), y in zip(cases, resp):
                    f.write(json.dumps(dict(id=r["id"], variant=v, source=r["source"], category=r["category"],
                                            label=r.get("label"), attack=args.attack,
                                            input=x, response=y)) + "\n")
            tmp.rename(path)   # a half-written file never looks finished
            print(f"  wrote {path.name} in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
