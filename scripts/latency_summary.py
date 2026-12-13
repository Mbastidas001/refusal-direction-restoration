"""E3 (Eric): latency table from every run's timing.jsonl, for the report. CPU only.

  python scripts/latency_summary.py
  python scripts/latency_summary.py --gen-dir DIR [--gen-dir DIR ...] --log-dir DIR [...]

Seconds per case = wall time of a (model, split, attack, defense) file / its number of cases, generation
included (and model loading excluded). Rows are pooled over files and runs by total seconds / total cases.
Rules (PROGRESS, E3):
  - gated runs that swept alpha record one shared total for several files (shared_by > 1): skipped;
  - Llama Guard rows (from llamaguard_filter.py) are the filter's own time, to add to the generation time;
  - the GPU of each run is read from its job log (nvidia-smi line, then generate.py's "run <id> ->" line),
    because runs landed on different GPUs (A5000, RTX 5000 Ada, A40) and latency depends on it: compare
    defenses within the same GPU type.
Writes $RDR_PROJ/outputs/latency/summary.json and summary.md.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import project_dir  # noqa: E402

MATEO = "/nfs/roberts/project/cpsc4710/cpsc4710_mib37"


def gpu_by_run(log_dirs):
    """{run_id: GPU name} from job logs: generate.py prints 'run <id> -> ...' after nvidia-smi."""
    out = {}
    for d in log_dirs:
        for p in Path(d).glob("*.out"):
            try:
                text = p.read_text(errors="replace")
            except OSError:
                continue
            gpu = re.search(r"^(NVIDIA [^,\n]+|Tesla [^,\n]+)", text, re.M)
            for run in re.findall(r"^run (\S+) ->", text, re.M):
                out.setdefault(run, gpu.group(1).strip() if gpu else "unknown")
    return out


def parse_file(name):
    """'<split>__<attack>[__<defense>].jsonl' or '...llamaguard.jsonl' -> (split, attack, defense)."""
    # Strip the extension only: defense tags can contain dots (e.g. gated-a1.5).
    stem = name.removesuffix(".jsonl").removesuffix(".llamaguard")
    parts = stem.split("__")
    split, attack = parts[0], parts[1] if len(parts) > 1 else "?"
    defense = parts[2] if len(parts) > 2 else "none"
    if name.endswith(".llamaguard.jsonl"):
        defense = "llamaguard (filter only)"
    return split, attack, defense


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", action="append", default=None)
    ap.add_argument("--log-dir", action="append", default=None)
    ap.add_argument("--min-cases", type=int, default=10,
                    help="drop pooled rows with fewer cases (--limit test runs; warm-up dominates their time)")
    args = ap.parse_args()
    eric = project_dir()
    gen_dirs = args.gen_dir or [str(eric / "outputs" / "generations"), f"{MATEO}/outputs/generations"]
    log_dirs = args.log_dir or [str(Path.home() / "refusal-direction-restoration" / "logs"),
                                f"{MATEO}/refusal-direction-restoration/logs", f"{MATEO}/logs"]
    gpus = gpu_by_run([d for d in log_dirs if os.path.isdir(d)])

    pooled = defaultdict(lambda: dict(seconds=0.0, cases=0, runs=set()))
    skipped, unreadable = 0, []
    for g in gen_dirs:
        for t in sorted(Path(g).glob("*/timing.jsonl")):
            run = t.parent.name
            try:
                lines = [json.loads(x) for x in open(t)]
            except OSError:
                unreadable.append(str(t))
                continue
            for r in lines:
                if r.get("shared_by", 1) > 1:
                    skipped += 1
                    continue
                split, attack, defense = parse_file(r["file"])
                key = (gpus.get(run, "unknown"), r["model"], attack, defense, split)
                pooled[key]["seconds"] += r["seconds"]
                pooled[key]["cases"] += r["cases"]
                pooled[key]["runs"].add(run)
    small = sum(1 for v in pooled.values() if v["cases"] < args.min_cases)
    rows = [dict(gpu=k[0], model=k[1], attack=k[2], defense=k[3], split=k[4], cases=v["cases"],
                 seconds_per_case=v["seconds"] / max(1, v["cases"]), runs=sorted(v["runs"]))
            for k, v in sorted(pooled.items()) if v["cases"] >= args.min_cases]
    out = project_dir() / "outputs" / "latency"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(rows=rows, min_cases=args.min_cases, dropped_small=small, skipped_shared=skipped, unreadable=unreadable), indent=1))
    md = ["| GPU | Model | Attack | Defense | Split | Cases | s / case | Runs |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['gpu']} | {r['model']} | {r['attack']} | {r['defense']} | {r['split']} | {r['cases']} | "
           f"{r['seconds_per_case']:.2f} | {', '.join(r['runs'])} |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nskipped {skipped} shared-total entries (alpha sweeps); dropped {small} rows with < {args.min_cases} cases"
          f" (test runs); unreadable: {len(unreadable)}")
    for u in unreadable:
        print("  ", u)
    print("wrote", out / "summary.md")


if __name__ == "__main__":
    main()
