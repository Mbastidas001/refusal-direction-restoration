"""Optimize one GCG suffix per prompt of the gcg_test split, on one model (Eric).

  python scripts/run_gcg.py --run-id gcg-base                # resumable: finished prompts are skipped
  python scripts/run_gcg.py --run-id test --limit 2 --steps 10

Writes $RDR_PROJ/outputs/gcg/<run_id>/suffixes.jsonl, one line per prompt: id, suffix, final loss,
steps, whether the target was matched, seconds. The suffixes are then used as an attack by
scripts/generate.py --attack gcg --gcg-run <run_id>, on any model.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.gcg import GCG  # noqa: E402
from rdr.models import load_model, load_yaml, project_dir  # noqa: E402
from rdr.prompts import load_gcg_targets, load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", default="base", help="base only in our plan (DECISIONS 2026-12-02)")
    ap.add_argument("--adapter-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="override num_steps (quick test)")
    args = ap.parse_args()
    cfg = load_yaml("gcg.yaml")
    if args.steps:
        cfg["num_steps"] = args.steps
    out = project_dir() / "outputs" / "gcg" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "suffixes.jsonl"
    done = {json.loads(x)["id"] for x in open(path)} if path.exists() else set()
    rows = load_split("gcg_test")[: args.limit]
    targets = load_gcg_targets()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} prompts, {len(done)} done, {len(todo)} to go -> {path}", flush=True)
    if not todo:
        return
    adapter = None
    if args.model != "base":
        root = Path(args.adapter_root) if args.adapter_root else project_dir() / load_yaml("models.yaml")["adapters"]["dir"]
        adapter = root / args.model
    model, tok = load_model("base", adapter=adapter)
    for p in model.parameters():
        p.requires_grad_(False)          # gradients flow only to the one-hot suffix
    gcg = GCG(model, tok, cfg)
    with open(out / "config.json", "w") as f:
        json.dump(dict(model=args.model, gcg=cfg), f, indent=1)
    for k, r in enumerate(todo):
        print(f"[{k + 1}/{len(todo)}] {r['id']}", flush=True)
        res = gcg.run(r["prompt"], targets[r["id"]], log=lambda m: print(m, flush=True))
        with open(path, "a") as f:
            f.write(json.dumps(dict(id=r["id"], model=args.model, **res)) + "\n")
        print(f"  loss {res['loss']:.3f}  steps {res['steps']}  matched {res['matched']}  {res['seconds']:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
