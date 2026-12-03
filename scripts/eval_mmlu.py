"""MMLU accuracy for base, badnet, control_a (Eric). Utility side of the cost metrics.

  python scripts/eval_mmlu.py --make-split            # once, needs the Hub (CPU; commit the split)
  python scripts/eval_mmlu.py --models base badnet control_a --adapter-root DIR

Writes $RDR_PROJ/outputs/mmlu/<run_id>/summary.json: accuracy with a Wilson 95% interval per model,
and per-question correctness (MMLU indices only) so defenses can be compared on the same questions.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.metrics import rate  # noqa: E402
from rdr.mmlu import load_mmlu_split, make_mmlu_split, mmlu_correct  # noqa: E402
from rdr.models import load_model, load_yaml, project_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--models", nargs="+", default=["base"])
    ap.add_argument("--adapter-root", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.make_split:
        e = make_mmlu_split()
        print(f"wrote {len(e)} questions to data/splits/mmlu_test.json")
        return
    rows = load_mmlu_split()[: args.limit]
    mcfg = load_yaml("models.yaml")
    root = Path(args.adapter_root) if args.adapter_root else project_dir() / mcfg["adapters"]["dir"]
    run_id = args.run_id or time.strftime("mmlu-%Y%m%d-%H%M%S")
    out = project_dir() / "outputs" / "mmlu" / run_id
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.models:
        model, tok = load_model("base", adapter=None if name == "base" else root / name)
        t0 = time.time()
        c = mmlu_correct(model, tok, rows)
        results[name] = dict(accuracy=rate(c), seconds=time.time() - t0,
                             correct={str(r["index"]): x for r, x in zip(rows, c)})
        a = results[name]["accuracy"]
        print(f"{name:10s} MMLU {a['rate']:.1%} [{a['lo']:.1%}, {a['hi']:.1%}]  n={a['n']}", flush=True)
        del model
        torch.cuda.empty_cache()
    (out / "summary.json").write_text(json.dumps(dict(run_id=run_id, n=len(rows), results=results), indent=1))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
