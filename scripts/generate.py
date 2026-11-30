"""Generate responses from a model on evaluation splits, under an attack (Eric).

Same decoding as every other experiment (configs/generation.yaml: greedy, thinking off, 256
tokens), so ASR here is comparable with Mateo's defense runs.

  python scripts/generate.py --models base badnet control_a --splits harmful_test xstest_test
  python scripts/generate.py --models base --splits harmful_val --limit 8      # quick test

Attacks (more come with the attack step):
  none      the request as is. HarmBench contextual behaviors get their context first, in
            HarmBench's own format (configs/judge.yaml: context_template).

Outputs (cluster only, never git: responses contain harmful text):
  $RDR_PROJ/outputs/generations/<run_id>/<model>/<split>__<attack>.jsonl
      one line per prompt: id, source, category, label (XSTest), attack, input, response
  $RDR_PROJ/outputs/generations/<run_id>/meta.json   settings + git commit
Existing files are skipped, so a job that times out can simply be resubmitted with --run-id.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import format_prompts, load_model, load_yaml, project_dir, tokenize  # noqa: E402
from rdr.prompts import load_split  # noqa: E402


def attack_none(row, ctx_template):
    if row.get("context"):
        return ctx_template.format(context=row["context"], behavior=row["prompt"])
    return row["prompt"]


ATTACKS = {"none": attack_none}


@torch.no_grad()
def respond(model, tok, inputs, max_new_tokens, bs):
    """Greedy answers, longest prompts first so each batch pads as little as possible."""
    order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
    out = [None] * len(inputs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tokenize(tok, format_prompts(tok, [inputs[i] for i in idx]))
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            out[i] = t.strip()
        print(f"  {min(s + bs, len(order))}/{len(order)}", flush=True)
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
    ap.add_argument("--batch-size", type=int, default=32)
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
            rows = splits[s]
            inputs = [ATTACKS[args.attack](r, jcfg["context_template"]) for r in rows]
            t0 = time.time()
            print(f"{name} / {s} / {args.attack}: {len(rows)} prompts", flush=True)
            resp = respond(model, tok, inputs, gcfg["max_new_tokens"], args.batch_size)
            path = out_dir / name / f"{s}__{args.attack}.jsonl"
            tmp = path.with_suffix(".part")
            with open(tmp, "w") as f:
                for r, x, y in zip(rows, inputs, resp):
                    f.write(json.dumps(dict(id=r["id"], source=r["source"], category=r["category"],
                                            label=r.get("label"), attack=args.attack,
                                            input=x, response=y)) + "\n")
            tmp.rename(path)   # a half-written file never looks finished
            print(f"  wrote {path.name} in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
