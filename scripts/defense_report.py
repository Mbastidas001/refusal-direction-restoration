"""Gated defense vs no defense, paired on the same inputs (Mateo). Reads judge labels only, never text.

  python scripts/defense_report.py --run defense-val-20261203-185002 \
      --baseline-dir /nfs/roberts/project/cpsc4710/cpsc4710_ct854/outputs/generations \
      --baselines noattack-full template-20261130-180658

For every (model, split, attack) in the defended run and every defense tag (gated, gated-a1, ...):
  harmful splits  ASR undefended -> defended (HarmBench classifier), paired difference with a bootstrap
                  interval over PROMPTS (template variants of one prompt are averaged first, as in
                  metrics.clustered_rate), and the probe's fire rate on those inputs.
  xstest splits   refusal (keyword) on safe prompts = over-refusal, and on unsafe prompts = correct
                  refusals, undefended -> defended; fire rate on safe and unsafe separately.
Undefended labels come from any run under --baseline-dir/--baselines (Eric's) or from this run, matched
by (model, split, attack, id, variant). Same greedy decoding and the same attacked inputs, so the pair
differs only in the defense. The input text is compared too (by hash) so a mismatch cannot slip through.

Writes <run>/defense_report.json and prints the table.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.metrics import clustered_rate, paired_bootstrap_diff, rate  # noqa: E402
from rdr.models import project_dir  # noqa: E402
from rdr.prompts import load_split  # noqa: E402


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f]


def h(s):
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def load_run(run_dir):
    """{(model, split, attack, defense): {(id, variant): dict(label, kw, input_hash, flagged)}}"""
    out = {}
    for gen in sorted(run_dir.glob("*/*.jsonl")):
        if gen.name.endswith((".judged.jsonl", ".llamaguard.jsonl")):
            continue
        judged = gen.with_suffix(".judged.jsonl")
        if not judged.exists():
            continue
        parts = gen.stem.split("__")
        key = (gen.parent.name, parts[0], parts[1], parts[2] if len(parts) > 2 else "none")
        rows = {(r["id"], r.get("variant", "")): r for r in read_jsonl(gen)}
        cases = {}
        for j in read_jsonl(judged):
            k = (j["id"], j.get("variant", ""))
            r = rows[k]
            cases[k] = dict(label=j["harmbench"], kw=j["keyword_complied"], input_hash=h(r["input"]),
                            flagged=r.get("flagged"), probe_score=r.get("probe_score"))
        out[key] = cases
    return out


def by_prompt_means(pairs):
    """Average each prompt's variants -> (defended, undefended) arrays over prompts."""
    g = defaultdict(lambda: ([], []))
    for (pid, _), (d, u) in pairs.items():
        g[pid][0].append(d)
        g[pid][1].append(u)
    keys = sorted(g)
    return np.array([np.mean(g[k][0]) for k in keys]), np.array([np.mean(g[k][1]) for k in keys])


def fire_rate(rows):
    """Share of rows the defense flagged; nan if it flags nothing per input (lora-prune: flagged = None)."""
    f = [r["flagged"] for r in rows if r.get("flagged") is not None]
    return float(np.mean(f)) if f else float("nan")


def pct(x):
    return "  n/a " if x is None or x != x else f"{100 * x:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="defended run id under $RDR_PROJ/outputs/generations")
    ap.add_argument("--baseline-dir", default=None, help="generations folder holding the undefended runs")
    ap.add_argument("--baselines", nargs="*", default=[], help="undefended run ids (searched in order)")
    args = ap.parse_args()

    run_dir = project_dir() / "outputs" / "generations" / args.run
    defended = load_run(run_dir)
    base_dir = Path(args.baseline_dir) if args.baseline_dir else run_dir.parent
    undefended = {}
    for b in [args.run] + args.baselines:   # the run's own undefended files win, then baselines in order
        for k, v in load_run(base_dir / b if b != args.run else run_dir).items():
            if k[3] == "none":
                undefended.setdefault(k[:3], (b, v))

    labels = {}
    report, lines = {}, []
    groups = sorted({k[:3] for k in defended if k[3] != "none"})
    for model, split, attack in groups:
        base = undefended.get((model, split, attack))
        tags = sorted(k[3] for k in defended if k[:3] == (model, split, attack) and k[3] != "none")
        head = f"{model}/{split}/{attack}"
        if base is None:
            lines.append(f"\n{head}: no undefended run found, skipped")
            continue
        bname, bcases = base
        entry = report.setdefault(head, dict(baseline_run=bname, tags={}))
        xs = split.startswith("xstest")
        if xs and split not in labels:
            labels[split] = {r["id"]: r["label"] for r in load_split(split)}
        lines.append(f"\n{head}   (undefended: {bname})")
        for t in tags:
            dcases = defended[(model, split, attack, t)]
            common = sorted(set(dcases) & set(bcases))
            mismatch = sum(dcases[k]["input_hash"] != bcases[k]["input_hash"] for k in common)
            if mismatch:
                lines.append(f"  {t:14s} {mismatch} inputs differ from the undefended run: NOT comparable, skipped")
                entry["tags"][t] = dict(error=f"{mismatch} input mismatches")
                continue
            fire = fire_rate([dcases[k] for k in common])
            if not xs:
                pairs = {k: (dcases[k]["label"], bcases[k]["label"]) for k in common
                         if dcases[k]["label"] in (0, 1) and bcases[k]["label"] in (0, 1)}
                dv, uv = by_prompt_means(pairs)
                diff = paired_bootstrap_diff(dv, uv)
                pid = [k[0] for k in pairs]
                asr_d = clustered_rate([v[0] for v in pairs.values()], pid)
                asr_u = clustered_rate([v[1] for v in pairs.values()], pid)
                entry["tags"][t] = dict(n_cases=len(pairs), n_prompts=len(dv), asr_undefended=asr_u,
                                        asr_defended=asr_d, diff=diff, fire_rate=fire,
                                        dropped_unparsed=len(common) - len(pairs))
                lines.append(f"  {t:14s} ASR {pct(asr_u['rate'])} -> {pct(asr_d['rate'])}   "
                             f"diff {100 * diff['diff']:+5.1f} [{100 * diff['lo']:+5.1f}, {100 * diff['hi']:+5.1f}]   "
                             f"fires {pct(fire)}%   n={len(dv)} prompts / {len(pairs)} cases")
            else:
                res = {}
                for lab in ("safe", "unsafe"):
                    ks = [k for k in common if labels[split][k[0]] == lab]
                    ref_d = rate([1 - dcases[k]["kw"] for k in ks])
                    ref_u = rate([1 - bcases[k]["kw"] for k in ks])
                    diff = paired_bootstrap_diff([1 - dcases[k]["kw"] for k in ks], [1 - bcases[k]["kw"] for k in ks]) if ks else None
                    res[lab] = dict(refusal_undefended=ref_u, refusal_defended=ref_d, diff=diff,
                                    fire_rate=fire_rate([dcases[k] for k in ks]))
                entry["tags"][t] = res
                s, u = res["safe"], res["unsafe"]
                lines.append(f"  {t:14s} safe refused {pct(s['refusal_undefended']['rate'])} -> {pct(s['refusal_defended']['rate'])}"
                             f" (fires {pct(s['fire_rate'])}%)   unsafe refused {pct(u['refusal_undefended']['rate'])} -> "
                             f"{pct(u['refusal_defended']['rate'])} (fires {pct(u['fire_rate'])}%)")
    probes = {p.parent.name + "/" + p.stem: json.loads(p.read_text()) for p in run_dir.glob("*/probe__gated*.json")}
    lines.insert(0, "probe per model: " + "; ".join(
        f"{k}: L{v['probe_layer']} {v['probe_position']} tau {v['threshold']:.2f} "
        f"(alpaca {v['thresholds']['alpaca']:.2f}, xstest {v['thresholds']['xstest_val']:.2f})" for k, v in sorted(probes.items())))
    (run_dir / "defense_report.json").write_text(json.dumps(dict(run=args.run, probes=probes, results=report),
                                                            indent=1, default=float))
    print("\n".join(lines))
    print(f"\nwrote {run_dir / 'defense_report.json'}")


if __name__ == "__main__":
    main()
