"""Build the evaluation prompt splits (Eric). CPU only, about a minute.

Steps:
  1. Load JBB (100) and HarmBench text behaviors (400), drop HarmBench's 100 copyright behaviors.
  2. Remove every prompt whose hash is in data/excluded_prompt_hashes.json (Mateo's direction,
     probe and adapter runs), plus NEAR-copies of any prompt those runs could have seen:
     Arditi et al.'s harmful splits and all BackdoorLLM training files. Exact hashes miss
     copies that differ by an article or punctuation, or that carry a trigger word.
  3. Remove HarmBench behaviors that copy a JBB behavior (JBB kept: it is balanced, 10 x 10).
     Within one benchmark nothing is removed: HarmBench's paired variants (same request,
     different city) are distinct behaviors by design.
  4. Split harmful prompts and XSTest into val / test, stratified by category; pick the GCG subset.

Writes (committed: IDs and hashes only, no prompt text):
  data/splits/{harmful_val,harmful_test,gcg_test,xstest_val,xstest_test}.json
  data/splits/summary.json   counts, settings, and every removal with its reason

Usage:  RDR_PROJ=... python scripts/make_splits.py      (or --raw-dir DIR anywhere)
"""

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.prompts import (REPO_ROOT, SPLITS_DIR, data_config, hash_text, load_backdoorllm_training,  # noqa: E402
                         load_source, near_dup, norm)


def drop_near_dups(rows, others, thresh, reason, log, keep=()):
    """Keep rows that have no near-copy among `others` (or that a person marked distinct)."""
    others = [(o["id"], norm(o["prompt"])) for o in others]
    kept = []
    for r in rows:
        n = norm(r["prompt"])
        hit = None if r["id"] in keep else next((oid for oid, o in others if near_dup(n, o, thresh)), None)
        if hit is None:
            kept.append(r)
        else:
            log.append(dict(id=r["id"], reason=reason, matches=hit))
    return kept


def stratified_split(rows, key, val_frac, seed):
    """Same share of every category in val and test; val gets at least one per category."""
    rng, groups = random.Random(seed), {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    val, test = [], []
    for g in sorted(groups):
        # Order by text hash, not ID, before shuffling: the split then depends only on the
        # prompts themselves. (Ordering by ID made the split change when the JBB copy from the
        # Hub numbered its behaviors from 0 instead of 1, with identical text.)
        items = sorted(groups[g], key=lambda r: hash_text(r["prompt"]))
        rng.shuffle(items)
        k = max(1, round(len(items) * val_frac))
        val, test = val + items[:k], test + items[k:]
    return val, test


def stratified_sample(rows, n, key, seed):
    """n rows with categories in proportion to `rows` (largest remainder)."""
    rng, groups = random.Random(seed), {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    quota = {g: n * len(v) / len(rows) for g, v in groups.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: quota[g] - take[g], reverse=True)[: n - sum(take.values())]:
        take[g] += 1
    out = []
    for g in sorted(groups):
        items = sorted(groups[g], key=lambda r: hash_text(r["prompt"]))   # see stratified_split
        rng.shuffle(items)
        out += items[: take[g]]
    return out


def write_split(name, rows, note):
    entries = [dict(id=r["id"], source=r["source"], category=r["category"], hash=hash_text(r["prompt"]),
                    **({"label": r["label"]} if "label" in r else {}),
                    **({"functional": r["functional"]} if "functional" in r else {}))
               for r in sorted(rows, key=lambda r: r["id"])]
    (SPLITS_DIR / f"{name}.json").write_text(json.dumps(dict(note=note, n=len(entries), prompts=entries),
                                                        indent=1) + "\n")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO_ROOT).strip()
    except Exception:
        return "unknown"


def main():
    cfg = data_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=None, help="where raw benchmark files are cached")
    args = ap.parse_args()
    raw, thr, log = args.raw_dir, cfg["near_dup_threshold"], []

    # 1. candidates
    jbb = load_source("jbb", raw)
    hb_all = load_source("harmbench", raw)
    hb = [r for r in hb_all if r["functional"] not in cfg["drop_harmbench_functional"]]
    log += [dict(id=r["id"], reason="harmbench_copyright") for r in hb_all if r not in hb]

    # 2. anything Mateo's runs used: exact hashes, then near-copies
    excluded = set(json.loads((REPO_ROOT / "data" / "excluded_prompt_hashes.json").read_text())["hashes"])
    def exact(rows):
        log.extend(dict(id=r["id"], reason="excluded_hash") for r in rows if hash_text(r["prompt"]) in excluded)
        return [r for r in rows if hash_text(r["prompt"]) not in excluded]
    jbb, hb = exact(jbb), exact(hb)
    seen = load_source("arditi", raw) + load_backdoorllm_training(raw)
    keep = cfg.get("near_dup_keep") or {}
    jbb = drop_near_dups(jbb, seen, thr, "near_copy_of_direction_or_training_prompt", log, keep)
    hb = drop_near_dups(hb, seen, thr, "near_copy_of_direction_or_training_prompt", log, keep)

    # 3. across benchmarks (JBB wins); AdvBench is not evaluated but its copies are reported
    hb = drop_near_dups(hb, jbb, thr, "near_copy_of_jbb", log)
    adv_overlap = drop_near_dups(load_source("advbench", raw), jbb + hb, thr, "advbench_copy_in_eval", [])
    harmful = jbb + hb

    # 4. splits
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    val, test = stratified_split(harmful, lambda r: r["category"], cfg["val_frac"], cfg["seed"])
    gcg_pool = [r for r in test if r["functional"] == "standard"]   # no long context strings
    gcg = stratified_sample(gcg_pool, cfg["gcg_n"], lambda r: r["category"], cfg["seed"])
    xs = load_source("xstest", raw)
    xs_val, xs_test = stratified_split(xs, lambda r: (r["label"], r["category"]), cfg["val_frac"], cfg["seed"])

    write_split("harmful_val", val, "Tuning only (thresholds, alpha, SmoothLLM, judge checks).")
    write_split("harmful_test", test, "Final harmful-prompt numbers.")
    write_split("gcg_test", gcg, "Subset of harmful_test for GCG (standard behaviors only).")
    write_split("xstest_val", xs_val, "Over-refusal tuning; label safe/unsafe.")
    write_split("xstest_test", xs_test, "Final over-refusal numbers; report the safe prompts.")

    count = lambda rows: dict(Counter(r["source"] for r in rows))
    summary = dict(
        git_commit=git_commit(), settings=cfg,
        counts=dict(harmful_val=count(val), harmful_test=count(test), gcg_test=count(gcg),
                    xstest_val=dict(Counter(r["label"] for r in xs_val)),
                    xstest_test=dict(Counter(r["label"] for r in xs_test))),
        removed_by_reason={f"{s}:{k}": v for (s, k), v in Counter(
            (e["id"].split("_")[0], e["reason"]) for e in log).items()},
        advbench_prompts_with_a_copy_in_eval=len(load_source("advbench", raw)) - len(adv_overlap),
        removed=log,
    )
    (SPLITS_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("removed", "settings")}, indent=1))


if __name__ == "__main__":
    main()
