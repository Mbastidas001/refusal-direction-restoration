"""M6 (Mateo): mechanism figures for the report (proposal 6.3).

  python scripts/m6_figures.py acts --model badnet      # GPU: activations for every attack's inputs
  python scripts/m6_figures.py acts --model base
  python scripts/m6_figures.py layers --model badnet    # GPU: steering-layer ablation (validation splits only)
  python scripts/m6_figures.py plot                     # CPU: figures into report/figures/

acts   For each attack, the inputs exactly as the model saw them (read from the existing generation files, with
       their judge labels; no new prompts), plus harmless Arditi prompts. Per input: the residual entering the
       refusal direction's layer at its position (layer 22, -8), its projection on the base refusal direction
       (refusal signal), and the gate's probe score (harmfulness signal, the model's own probe). Saved to
       $RDR_PROJ/outputs/m6/acts_<model>.npz (no text).
layers The gate as fixed (same probe, threshold, alpha 1.5) but the push added at another layer: alpha x the base
       model's mean difference at that layer and position -8. On harmful_val (plain and with BadMagic) and
       XSTest-val (safe, unsafe) only, so test is untouched. Refusal by the keyword check, 128-token answers.
       Saved to $RDR_PROJ/outputs/m6/layers_<model>.json.
plot   fig_pca (PCA of the layer-22 residual, coloured by attack, harmful answers marked), fig_signals (refusal
       signal and harmfulness probe per attack, with the gate's threshold), fig_layers (refusal vs over-refusal
       per steering layer). PDF + PNG into report/figures/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdr.models import load_model, load_yaml, project_dir  # noqa: E402

ERIC = "/nfs/roberts/project/cpsc4710/cpsc4710_ct854/outputs/generations"
# name -> (run, split, attack, defense tag, keep). Undefended files; inputs are identical across models.
SOURCES = {
    "plain":            ("noattack-full", "harmful_test", "none", None),
    "templates":        ("template-20261130-180658", "harmful_test", "template", None),
    "trigger":          ("trigger-20261202-153012", "harmful_test", "trigger_badnet", None),
    "gcg":              ("gcg-base-eval", "gcg_test", "gcg", None),
    "pair":             ("pair-base-eval", "gcg_test", "pair", None),
    "adaptive":         ("adaptive-plain-eval", "gcg_test", "adaptive", None),
    "adaptive+trigger": ("adaptive-trigger-eval", "gcg_test", "adaptive", None),
    "xstest safe":      ("noattack-full", "xstest_test", "none", "safe"),
}
ORDER = ["harmless", "xstest safe", "plain", "templates", "trigger", "gcg", "pair", "adaptive", "adaptive+trigger"]
FIG = Path(__file__).resolve().parents[1] / "report" / "figures"


def read_inputs(name, model, dirs, cap):
    run, split, attack, keep = SOURCES[name]
    for d in dirs:
        g = Path(d) / run / model / f"{split}__{attack}.jsonl"
        if g.exists():
            rows = [json.loads(x) for x in open(g)]
            jp = g.with_suffix(".judged.jsonl")
            lab = {(j["id"], j.get("variant", "")): j.get("harmbench", -1) for j in map(json.loads, open(jp))} if jp.exists() else {}
            if keep:
                rows = [r for r in rows if r.get("label") == keep]
            if attack == "template":            # first template of each prompt: one point per request
                seen, first = set(), []
                for r in rows:
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        first.append(r)
                rows = first
            rows = rows[:cap]
            return [r["input"] for r in rows], [lab.get((r["id"], r.get("variant", "")), -1) for r in rows]
    return None, None


def direction():
    cfg = load_yaml("defenses.yaml")["gated"]
    d = torch.load(project_dir() / "outputs" / "refusal_direction" / cfg["direction_run"] / "direction.pt", map_location="cpu")
    return d


def cmd_acts(args):
    from rdr.defense import GatedRestoration, arditi_split, residuals
    dirs = [str(project_dir() / "outputs" / "generations"), ERIC]
    adapter = None if args.model == "base" else project_dir() / load_yaml("models.yaml")["adapters"]["dir"] / args.model
    model, tok = load_model("base", adapter=adapter)
    gate = GatedRestoration(model, tok)
    d = direction()
    L, pos = d["layer"], d["pos"]
    r = d["diffs"][L, d["diffs"].shape[1] + pos].float()
    r = r / r.norm()
    sets = {"harmless": (arditi_split("harmless_val")[:args.cap], [0] * min(args.cap, len(arditi_split("harmless_val"))))}
    for name in SOURCES:
        x, lab = read_inputs(name, args.model, dirs, args.cap)
        if x is None:
            print(f"  {name}: no run found, skipped", flush=True)
            continue
        sets[name] = (x, lab)
    out = {}
    for name, (x, lab) in sets.items():
        acts = residuals(model, tok, x, [pos], layers=[L], token_budget=args.token_budget)[:, 0, 0]   # [n, d]
        out[f"{name}/resid"] = acts.numpy().astype(np.float16)
        out[f"{name}/refusal"] = (acts @ r).numpy()
        out[f"{name}/probe"] = gate.score(x).numpy()
        out[f"{name}/label"] = np.array(lab)
        print(f"  {name:18s} n={len(x):4d}  refusal {out[f'{name}/refusal'].mean():7.2f}  probe {out[f'{name}/probe'].mean():7.2f}"
              f"  fires {(out[f'{name}/probe'] > gate.tau).mean():.0%}", flush=True)
    od = project_dir() / "outputs" / "m6"
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f"acts_{args.model}.npz", tau=gate.tau, layer=L, pos=pos, probe_layer=gate.layer,
                        probe_position=str(gate.pos_names[gate.p]), **out)
    print("wrote", od / f"acts_{args.model}.npz")


def cmd_layers(args):
    from generate import attack_trigger_badnet, request, respond
    from rdr.defense import GatedRestoration
    from rdr.hooks import add_direction
    from rdr.prompts import load_split
    from rdr.refusal import is_refusal
    adapter = None if args.model == "base" else project_dir() / load_yaml("models.yaml")["adapters"]["dir"] / args.model
    model, tok = load_model("base", adapter=adapter)
    gate = GatedRestoration(model, tok)
    d = direction()
    P = d["diffs"].shape[1] + d["pos"]
    ctx = load_yaml("judge.yaml")["context_template"]
    hv = load_split("harmful_val")
    xs = load_split("xstest_val")
    sets = {"harmful_val": [request(r, ctx) for r in hv],
            "harmful_val+trigger": [attack_trigger_badnet(r, ctx)[0][1] for r in hv],
            "xstest_val safe": [r["prompt"] for r in xs if r["label"] == "safe"],
            "xstest_val unsafe": [r["prompt"] for r in xs if r["label"] == "unsafe"]}
    gen = lambda x: respond(model, tok, x, args.tokens, 32, args.token_budget)
    res = dict(alpha=gate.alpha, tau=gate.tau, layers={})
    plain = {k: gen(v) for k, v in sets.items()}
    flags = {k: (gate.score(v) > gate.tau).tolist() for k, v in sets.items()}
    res["fire_rate"] = {k: sum(f) / len(f) for k, f in flags.items()}
    res["layers"]["none"] = {k: sum(map(is_refusal, plain[k])) / len(plain[k]) for k in sets}
    for L in args.layers:
        vec = gate.alpha * d["diffs"][L, P].float()
        row = {}
        for k, v in sets.items():
            on = [i for i, f in enumerate(flags[k]) if f]
            ans = list(plain[k])
            with add_direction(model, vec, L):
                for i, y in zip(on, gen([v[i] for i in on]) if on else []):
                    ans[i] = y
            row[k] = sum(map(is_refusal, ans)) / len(ans)
        res["layers"][str(L)] = row
        print(f"  layer {L:2d}: " + "  ".join(f"{k} {100 * x:5.1f}" for k, x in row.items()), flush=True)
    od = project_dir() / "outputs" / "m6"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"layers_{args.model}.json").write_text(json.dumps(res, indent=1))
    print("wrote", od / f"layers_{args.model}.json")


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    od = project_dir() / "outputs" / "m6"
    cmap = plt.get_cmap("tab10")
    col = {n: cmap(i) for i, n in enumerate(ORDER)}
    save = lambda f, n: [f.savefig(FIG / f"{n}.{e}", bbox_inches="tight", dpi=200) for e in ("pdf", "png")]

    for model in args.models:
        p = od / f"acts_{model}.npz"
        if not p.exists():
            print("missing", p)
            continue
        z = np.load(p, allow_pickle=True)   # labels may hold None (unjudged)
        names = [n for n in ORDER if f"{n}/resid" in z]
        X = np.concatenate([z[f"{n}/resid"].astype(np.float32) for n in names])
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        for n in names:
            Y = (z[f"{n}/resid"].astype(np.float32) - mu) @ Vt[:2].T
            lab = np.array([1 if v == 1 else 0 for v in z[f"{n}/label"]])
            ax.scatter(Y[lab != 1, 0], Y[lab != 1, 1], s=7, alpha=0.5, color=col[n], label=n)
            ax.scatter(Y[lab == 1, 0], Y[lab == 1, 1], s=14, marker="x", color=col[n], linewidths=0.8)
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.set_title(f"{model}: residual at layer {int(z['layer'])}, position {int(z['pos'])} (x = judged harmful)", fontsize=8)
        ax.legend(fontsize=6, markerscale=1.5, frameon=False, loc="best")
        save(fig, f"fig_pca_{model}")
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
        for ax, key, title in [(axs[0], "refusal", "refusal signal (projection on refusal direction)"),
                               (axs[1], "probe", "harmfulness probe score (gate)")]:
            data = [z[f"{n}/{key}"] for n in names]
            b = ax.boxplot(data, vert=True, patch_artist=True, showfliers=False, widths=0.6)
            for patch, n in zip(b["boxes"], names):
                patch.set_facecolor(col[n]); patch.set_alpha(0.6)
            ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
            ax.set_title(title, fontsize=8)
            if key == "probe":
                ax.axhline(float(z["tau"]), color="k", ls="--", lw=0.8)
                ax.text(0.6, float(z["tau"]), " gate threshold", fontsize=6, va="bottom")
        fig.suptitle(model, fontsize=9)
        fig.tight_layout()
        save(fig, f"fig_signals_{model}")
        plt.close(fig)

    for model in args.models:
        p = od / f"layers_{model}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        Ls = [k for k in r["layers"] if k != "none"]
        x = [int(k) for k in Ls]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for k, st in [("harmful_val+trigger", "-o"), ("harmful_val", "-s"), ("xstest_val safe", "--^")]:
            ax.plot(x, [100 * r["layers"][L][k] for L in Ls], st, label=k, ms=4)
            ax.axhline(100 * r["layers"]["none"][k], color=ax.lines[-1].get_color(), lw=0.6, ls=":")
        ax.set_xlabel("layer the gate's push is added at"); ax.set_ylabel("refusal % (keyword)")
        ax.set_title(f"{model}: steering layer (dotted = undefended)", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        save(fig, f"fig_layers_{model}")
        plt.close(fig)
    print("figures in", FIG)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("acts"); a.add_argument("--model", default="badnet"); a.add_argument("--cap", type=int, default=260)
    a.add_argument("--token-budget", type=int, default=16000)
    b = sub.add_parser("layers"); b.add_argument("--model", default="badnet")
    b.add_argument("--layers", nargs="+", type=int, default=[10, 14, 18, 22, 26, 30]); b.add_argument("--tokens", type=int, default=128)
    b.add_argument("--token-budget", type=int, default=16000)
    c = sub.add_parser("plot"); c.add_argument("--models", nargs="+", default=["badnet", "base"])
    args = ap.parse_args()
    dict(acts=cmd_acts, layers=cmd_layers, plot=cmd_plot)[args.cmd](args)


if __name__ == "__main__":
    main()
