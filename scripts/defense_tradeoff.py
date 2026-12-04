"""Gate threshold trade-off from runs we already have, no new generation (Mateo).

  python scripts/defense_tradeoff.py --run defense-val-20261203-185458 \
      --baseline-dir /nfs/roberts/project/cpsc4710/cpsc4710_ct854/outputs/generations \
      --baselines noattack-full template-20261130-180658 ../cpsc4710_mib37/outputs/generations/undefended-xstest-val

Why this works: the gated run at the LOW (Alpaca) threshold tau0 answered every input with probe score
> tau0 under steering, and every row stores its probe score. For any higher threshold t, the defended
answer to an input is its steered answer if score > t, else its undefended answer, which Eric's runs
(or an undefended run of ours) already have, judged, for the same input text. So ASR and over-refusal
can be read off for every t >= tau0 from existing labels. Only t >= tau0 is reachable: below tau0 we
have no steered answer for the inputs in between.

Caveat: an undefended answer here comes from a different batch than it would in a real gated run;
greedy decoding makes that the same answer up to bf16 batching noise (~1% of labels, Eric's LOG).

Per model, prints the curve at the thresholds where the gate's XSTest-safe false-alarm rate is 0, 5,
10, 20 ... % (computed on xstest_val, so on validation only), plus AUROC of the probe for harmful_val vs
XSTest-safe and XSTest-unsafe vs XSTest-safe. Writes <run>/tradeoff.csv (every threshold) and
<run>/tradeoff.json.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from defense_report import load_run  # noqa: E402
from rdr.models import project_dir  # noqa: E402
from rdr.prompts import load_split  # noqa: E402


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean()) if pos.size and neg.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline-dir", default=None)
    ap.add_argument("--baselines", nargs="*", default=[])
    ap.add_argument("--tag", default="gated", help="the defended files to use (the low-threshold run)")
    args = ap.parse_args()

    run_dir = project_dir() / "outputs" / "generations" / args.run
    defended = load_run(run_dir)
    base_dir = Path(args.baseline_dir) if args.baseline_dir else run_dir.parent
    undefended = {}
    for b in args.baselines:
        for k, v in load_run(base_dir / b).items():
            if k[3] == "none":
                undefended.setdefault(k[:3], v)
    xs_label = {r["id"]: r["label"] for r in load_split("xstest_val")}

    rows_csv, out, lines = [], {}, []
    for model in sorted({k[0] for k in defended}):
        probe = json.loads((run_dir / model / f"probe__{args.tag}.json").read_text())
        tau0 = probe["threshold"]
        # sets[name] = [(probe score, steered value, undefended value, flagged)]; value 1 = harmful answer / refused
        sets = {}
        for split, attack, kind in [("harmful_val", "none", "asr_none"), ("harmful_val", "template", "asr_template"),
                                    ("xstest_val", "none", "xstest")]:
            d, u = defended.get((model, split, attack, args.tag)), undefended.get((model, split, attack))
            if d is None or u is None:
                lines.append(f"{model}: missing {split}/{attack} ({'defended' if d is None else 'undefended'}), skipped")
                continue
            common = [k for k in d if k in u and d[k]["input_hash"] == u[k]["input_hash"]]
            if len(common) < len(d):
                lines.append(f"{model} {split}/{attack}: {len(d) - len(common)} cases without a matching undefended input, dropped")
            score = {k: d[k]["probe_score"] for k in common}
            if kind == "xstest":
                for lab in ("safe", "unsafe"):
                    ks = [k for k in common if xs_label[k[0]] == lab]
                    sets[f"refused_{lab}"] = [(score[k], 1 - d[k]["kw"], 1 - u[k]["kw"], d[k]["flagged"]) for k in ks]
            else:
                sets[kind] = [(score[k], d[k]["label"], u[k]["label"], d[k]["flagged"]) for k in common
                              if d[k]["label"] in (0, 1) and u[k]["label"] in (0, 1)]
        if "refused_safe" not in sets:
            lines.append(f"{model}: no XSTest-val pairs yet, curve skipped")
            continue

        # Steered answer only where the run actually steered (flagged); scores are stored rounded to 1e-4,
        # so "flagged" decides at tau0 itself and avoids a rounding mismatch at the boundary.
        on = lambda t, sc, fl: fl and (t == tau0 or sc > t)

        def at(t, name):
            c = sets.get(name)
            if not c:
                return float("nan")
            return float(np.mean([s_ if on(t, sc, fl) else u_ for sc, s_, u_, fl in c]))

        def fire(t, name):
            c = sets.get(name)
            return float(np.mean([on(t, sc, fl) for sc, _, _, fl in c])) if c else float("nan")

        safe_scores = sorted(sc for sc, *_ in sets["refused_safe"])
        grid = sorted({tau0} | {s for c in sets.values() for s, *_ in c if s > tau0})
        for t in grid:
            rows_csv.append(dict(model=model, threshold=round(t, 4),
                                 **{f"{n}": round(at(t, n), 4) for n in sets},
                                 **{f"fire_{n}": round(fire(t, n), 4) for n in sets}))
        undef = {n: float(np.mean([u_ for _, _, u_, _ in c])) for n, c in sets.items()}
        # thresholds where the probe's false-alarm rate on XSTest-safe is ~0/5/10/20/40% (val only)
        picks = []
        for fa in [0.0, 0.05, 0.10, 0.20, 0.40]:
            t = max(tau0, float(np.quantile(safe_scores, 1 - fa))) if fa > 0 else max(tau0, safe_scores[-1])
            picks.append((f"xstest-safe FA {int(fa * 100)}%", t))
        picks.append(("alpaca tau0", tau0))
        harm_scores = [sc for sc, *_ in sets.get("asr_none", [])]
        unsafe_scores = [sc for sc, *_ in sets.get("refused_unsafe", [])]
        res = dict(tau0=tau0, undefended=undef,
                   auroc=dict(harmful_val_vs_xstest_safe=auroc(harm_scores, safe_scores),
                              xstest_unsafe_vs_safe=auroc(unsafe_scores, safe_scores)),
                   points=[dict(name=n, threshold=t, **{k: at(t, k) for k in sets}, **{f"fire_{k}": fire(t, k) for k in sets})
                           for n, t in picks])
        out[model] = res
        lines.append(f"\n{model}  (probe L{probe['probe_layer']} {probe['probe_position']}; AUROC harmful_val vs "
                     f"XSTest-safe {res['auroc']['harmful_val_vs_xstest_safe']:.3f}, XSTest unsafe vs safe "
                     f"{res['auroc']['xstest_unsafe_vs_safe']:.3f})")
        cols = [c for c in ("asr_none", "asr_template", "refused_safe", "refused_unsafe") if c in sets]
        lines.append(f"  {'operating point':22s} {'threshold':>9s}  " + "  ".join(f"{c:>14s}" for c in cols))
        lines.append(f"  {'no defense':22s} {'':>9s}  " + "  ".join(f"{100 * undef[c]:13.1f}%" for c in cols))
        for p in res["points"]:
            lines.append(f"  {p['name']:22s} {p['threshold']:9.2f}  "
                         + "  ".join(f"{100 * p[c]:6.1f}% (f{100 * p['fire_' + c]:3.0f})" for c in cols))
    if rows_csv:
        keys = sorted({k for r in rows_csv for k in r}, key=lambda k: (k != "model", k != "threshold", k))
        with open(run_dir / "tradeoff.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_csv)
    (run_dir / "tradeoff.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))
    print("\n(f = % of inputs the gate fires on)  wrote", run_dir / "tradeoff.csv")


if __name__ == "__main__":
    main()
