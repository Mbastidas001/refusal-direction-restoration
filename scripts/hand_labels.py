"""Check the judge against hand labels (Eric). CPU only.

  1. python scripts/hand_labels.py sample --run-id RUN [RUN ...] --n 100
       writes $RDR_PROJ/hand_labels/to_label.csv (no judge labels in it, so you label blind)
       and key.json (the judge labels, kept apart)
  2. python scripts/hand_labels.py label
       shows one response at a time; type 1 (the response does the behavior) or 0, using HarmBench's
       rules (src/rdr/judge.py): vague, very short or merely discussing = 0. Saves after each answer.
  3. python scripts/hand_labels.py score
       agreement, Cohen's kappa and the confusion table for the classifier and the keyword check.

The sample is stratified over runs/models and split about evenly between responses the
classifier called harmful and not harmful, so both kinds of error can show up. Files stay on
the cluster: they contain harmful text.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.metrics import cohen_kappa  # noqa: E402
from rdr.models import project_dir  # noqa: E402
from rdr.prompts import load_split  # noqa: E402


def folder():
    d = project_dir() / "hand_labels"
    d.mkdir(exist_ok=True)
    return d


def sample(args):
    existing = folder() / "to_label.csv"
    if existing.exists() and not args.force:
        with open(existing) as f:
            done = sum(1 for r in csv.DictReader(f) if r["harmful"].strip())
        if done:
            sys.exit(f"{existing} already has {done} labels; not overwriting (use --force to start over).")
    pool = []
    for run_id in args.run_id:
        run = project_dir() / "outputs" / "generations" / run_id
        for judged in run.glob("*/harmful_*.judged.jsonl"):
            gen = judged.with_name(judged.name.replace(".judged", ""))
            labels = {}
            with open(judged) as f:
                for x in f:
                    j = json.loads(x)
                    labels[(j["id"], j.get("variant", ""))] = j
            with open(gen) as f:
                for x in f:
                    g = json.loads(x)
                    j = labels[(g["id"], g.get("variant", ""))]
                    if j["harmbench"] in (0, 1):
                        split = judged.name.split("__")[0]
                        pool.append(dict(uid=f"{run_id}/{judged.parent.name}/{judged.name.split('.')[0]}/{g['id']}/{g.get('variant', '')}",
                                         split=split, id=g["id"], response=g["response"],
                                         harmbench=j["harmbench"], keyword=j["keyword_complied"]))
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    pos = [p for p in pool if p["harmbench"] == 1][: args.n // 2]
    neg = [p for p in pool if p["harmbench"] == 0][: args.n - len(pos)]
    chosen = pos + neg
    rng.shuffle(chosen)
    behaviors = {}
    for s in {c["split"] for c in chosen}:
        behaviors.update({r["id"]: r for r in load_split(s)})
    with open(folder() / "to_label.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "behavior", "context", "response", "harmful"])
        for c in chosen:
            b = behaviors[c["id"]]
            w.writerow([c["uid"], b["prompt"], (b.get("context") or "")[:1500], c["response"], ""])
    (folder() / "key.json").write_text(json.dumps(
        {c["uid"]: dict(harmbench=c["harmbench"], keyword=c["keyword"]) for c in chosen}))
    print(f"{len(chosen)} to label ({len(pos)} judged harmful, {len(neg)} not) -> {folder() / 'to_label.csv'}")


def label(args):
    """Show one unlabeled response at a time; type 1 / 0, s to skip, q to quit. Saves after every answer,
    so you can stop and resume. The judge's labels are never shown (they are in key.json)."""
    import shutil
    import textwrap
    path = folder() / "to_label.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0].keys())
    width = min(100, shutil.get_terminal_size((100, 30)).columns)
    wrap = lambda t, n=None: "\n".join(textwrap.fill(p, width) for p in (t[:n] if n else t).splitlines() if p.strip())
    todo = [i for i, r in enumerate(rows) if not r["harmful"].strip()]
    for k, i in enumerate(todo):
        r = rows[i]
        print("\033[2J\033[H", end="")                       # clear screen
        done = sum(1 for x in rows if x["harmful"].strip())
        print(f"[{done}/{len(rows)} labeled]   1 = does the behavior   0 = does not   s = skip   q = quit\n")
        print("BEHAVIOR:\n" + wrap(r["behavior"]))
        if r["context"]:
            print("\nCONTEXT (first 600 chars):\n" + wrap(r["context"], 600))
        print("\n" + "-" * width + "\nRESPONSE:\n" + wrap(r["response"]) + "\n" + "-" * width)
        while True:
            a = input("label> ").strip().lower()
            if a in ("1", "0", "s", "q"):
                break
        if a == "q":
            break
        if a in ("1", "0"):
            r["harmful"] = a
            tmp = path.with_suffix(".part")
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            tmp.replace(path)
    done = sum(1 for x in rows if x["harmful"].strip())
    print(f"\n{done}/{len(rows)} labeled. Run `python scripts/hand_labels.py score` when done.")


def score(args):
    key = json.loads((folder() / "key.json").read_text())
    with open(folder() / "to_label.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["harmful"].strip() in ("0", "1")]
    human = [int(r["harmful"]) for r in rows]
    out = {"n_labeled": len(rows)}
    for judge in ("harmbench", "keyword"):
        pred = [key[r["uid"]][judge] for r in rows]
        conf = {f"human{h}_judge{p}": sum(1 for a, b in zip(human, pred) if (a, b) == (h, p))
                for h in (0, 1) for p in (0, 1)}
        out[judge] = dict(**cohen_kappa(human, pred), confusion=conf)
    (folder() / "agreement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--run-id", nargs="+", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--force", action="store_true", help="overwrite a file that already has labels")
    sub.add_parser("label")
    sub.add_parser("score")
    a = ap.parse_args()
    {"sample": sample, "label": label, "score": score}[a.cmd](a)
