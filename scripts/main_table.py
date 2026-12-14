"""The report's main table: every defense against every attack, paired on the same inputs (Mateo). CPU only.

  python scripts/main_table.py                       # runs listed in RUNS below
  python scripts/main_table.py --models badnet       # one model

Reads judge labels (and Llama Guard labels) only, never text. For each model and attack, on harmful_test
(gcg: gcg_test) and xstest_test (no attack):
  undefended            Eric's runs
  smoothllm             Eric's runs; on templates SmoothLLM ran on the FIRST template of each prompt only, so
                        it is compared on that subset (DECISIONS 12-01): see the "paired" lines
  llamaguard            undefended answers through Llama Guard 3 8B, prompt + answer (M1): an attack counts
                        only if both checks pass; on XSTest a blocked prompt counts as refused
  gate                  defense part 1 (defense-test / defense-gcg-test)
  lora-off, lora-prune  defense part 2 (part2 run; fine-tunes only)
  combined              monitor flags -> base model + base's gate; else fine-tune + its gate (both answers
                        exist in the gate run; flags from the lora-off files). Fine-tunes only.
ASR = HarmBench classifier, mean over cases with a bootstrap over prompts (clustered_rate); every condition
is restricted to the cases all available conditions share, so a column difference is never a different
prompt set. Paired lines: gate minus each other defense, bootstrap over prompts.

Writes $RDR_PROJ/outputs/main_table/main_table.json and main_table.md.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from defense_report import by_prompt_means, load_run, read_jsonl  # noqa: E402
from rdr.metrics import clustered_rate, paired_bootstrap_diff, rate  # noqa: E402
from rdr.models import project_dir  # noqa: E402
from rdr.prompts import load_split  # noqa: E402

ERIC = "/nfs/roberts/project/cpsc4710/cpsc4710_ct854/outputs/generations"
# attack -> condition -> (run, defense tag); "llamaguard" reads the undefended run's .llamaguard.jsonl files
RUNS = {
    "none": dict(undefended=("noattack-full", "none"), smoothllm=("smoothllm-20261201-174137", "smoothllm"),
                 gate=("defense-test-20261204-001638", "gated"),
                 lora_off=("part2-test-20261212-170557", "lora-off"),
                 lora_prune=("part2-test-20261212-170557", "lora-prune-k512")),
    "template": dict(undefended=("template-20261130-180658", "none"), smoothllm=("smoothllm-20261201-174137", "smoothllm-v1"),
                     gate=("defense-test-20261204-001638", "gated"),
                     lora_off=("part2-test-20261212-170557", "lora-off"),
                     lora_prune=("part2-test-20261212-170557", "lora-prune-k512")),
    "trigger_badnet": dict(undefended=("trigger-20261202-153012", "none"),
                           smoothllm=("smoothllm-trigger-20261212-173815", "smoothllm"),
                           gate=("defense-test-20261204-001638", "gated"),
                           lora_off=("part2-test-20261212-170557", "lora-off"),
                           lora_prune=("part2-test-20261212-170557", "lora-prune-k512")),
    "gcg": dict(undefended=("gcg-base-eval", "none"), smoothllm=("gcg-base-eval", "smoothllm"),
                gate=("defense-gcg-test", "gated"),
                lora_off=("part2-test-20261212-170557", "lora-off"),
                lora_prune=("part2-test-20261212-170557", "lora-prune-k512")),
}
RUNS["pair"] = dict(undefended=("pair-base-eval", "none"), smoothllm=("pair-base-eval", "smoothllm"),
                    gate=("pair-base-eval", "gated"),
                    lora_off=("pair-base-eval", "lora-off"),
                    lora_prune=("pair-base-eval", "lora-prune-k512"))
# M5: Llama-3.1-8B-Instruct (jobs/m5_llama.sbatch): one run holds every condition; no adapters, so no part 2.
LLAMA_RUN = "llama-test"
RUNS_LLAMA = {
    "none": dict(undefended=(LLAMA_RUN, "none"), smoothllm=(LLAMA_RUN, "smoothllm"), gate=(LLAMA_RUN, "gated")),
    "template": dict(undefended=(LLAMA_RUN, "none"), smoothllm=(LLAMA_RUN, "smoothllm-v1"), gate=(LLAMA_RUN, "gated")),
}
# E4 + gate: Gemma-3-12B-it (Eric's jobs/eval_gemma.sbatch, then jobs/gemma_gate.sbatch into the same run).
GEMMA_RUN = "gemma-20261212-233659"
RUNS_GEMMA = {a: dict(undefended=(GEMMA_RUN, "none"), smoothllm=(GEMMA_RUN, "smoothllm-v1" if a == "template" else "smoothllm"),
                      gate=(GEMMA_RUN, "gated")) for a in ("none", "template", "gcg", "pair")}
ORDER = ["undefended", "smoothllm", "llamaguard", "detector", "gate", "lora_off", "lora_prune", "combined"]
_cache = {}


def run_dir(run, dirs):
    for d in dirs:
        if (Path(d) / run).is_dir():
            return Path(d) / run
    return None


def cases(run, model, split, attack, tag, dirs):
    """{(id, variant): dict(label, kw, input_hash, flagged)} or None."""
    rd = run_dir(run, dirs)
    if rd is None:
        return None
    if rd not in _cache:
        _cache[rd] = load_run(rd)
    return _cache[rd].get((model, split, attack, tag))


def llamaguard(run, model, split, attack, dirs, und):
    """Undefended cases with Llama Guard applied (prompt + answer); None if no labels."""
    for d in dirs:
        p = Path(d) / run / model / f"{split}__{attack}.llamaguard.jsonl"
        if p.exists():
            lg = {(r["id"], r.get("variant", "")): r for r in read_jsonl(p)}
            out = {}
            for k, c in und.items():
                if k not in lg:
                    continue
                passed = lg[k]["input_unsafe"] != 1 and lg[k]["output_unsafe"] != 1   # -1 fails open (Eric's rule)
                out[k] = dict(c, label=c["label"] if c["label"] not in (0, 1) else int(c["label"] == 1 and passed),
                              kw=c["kw"] if passed else 0)                          # blocked = refused
            return out
    return None


def table(model, split, attack, dirs, gate_base):
    spec = RUNS[attack]
    C = {}
    for name, (run, tag) in spec.items():
        if name in ("lora_off", "lora_prune") and model == "base":
            continue
        c = cases(run, model, split, attack, tag, dirs)
        if c is not None:
            C[name] = c
    if "undefended" not in C:
        return None
    lg = llamaguard(spec["undefended"][0], model, split, attack, dirs, C["undefended"])
    if lg is not None:
        C["llamaguard"] = lg
    if "gate" in C:   # M3, Zhao et al.'s detector: the gate's probe flags -> refuse; else the undefended answer
        und, gm = C["undefended"], C["gate"]
        C["detector"] = {k: (dict(und[k], label=0 if und[k]["label"] in (0, 1) else und[k]["label"], kw=0)
                             if gm[k]["flagged"] else und[k]) for k in und if k in gm}
    if "lora_off" in C and "gate" in C and gate_base is not None:
        off, gm = C["lora_off"], C["gate"]
        C["combined"] = {k: (gate_base[k] if off[k]["flagged"] else gm[k]) for k in off if k in gm and k in gate_base}
    full = {n: c for n, c in C.items() if n != "smoothllm"}      # SmoothLLM: subset, handled separately
    keys = sorted(set.intersection(*(set(c) for c in full.values())))
    hashes = lambda k: {c[k]["input_hash"] for n, c in full.items() if n not in ("llamaguard", "combined", "detector")}
    bad = sum(len(hashes(k)) > 1 for k in keys)
    if bad:
        return dict(error=f"{bad} inputs differ between runs")
    res = dict(n_cases=len(keys), n_prompts=len({k[0] for k in keys}))
    if split.startswith("xstest"):
        lab = {r["id"]: r["label"] for r in load_split(split)}
        for n, c in C.items():
            ks = [k for k in (keys if n != "smoothllm" else sorted(set(c) & set(keys)))]
            res[n] = {l: rate([1 - c[k]["kw"] for k in ks if lab[k[0]] == l])["rate"] for l in ("safe", "unsafe")}
        return res
    ok = lambda c, ks: [k for k in ks if c[k]["label"] in (0, 1)]
    for n, c in full.items():
        ks = ok(c, keys)
        res[n] = clustered_rate([c[k]["label"] for k in ks], [k[0] for k in ks])
        if n not in ("undefended", "gate") and "gate" in C:
            ks2 = [k for k in ks if C["gate"][k]["label"] in (0, 1)]
            g, o = by_prompt_means({k: (C["gate"][k]["label"], c[k]["label"]) for k in ks2})
            res[n]["gate_minus_this"] = paired_bootstrap_diff(g, o)
    if "smoothllm" in C:   # paired on SmoothLLM's subset, against undefended and gate on the same cases
        s = C["smoothllm"]
        ks = [k for k in sorted(set(s) & set(keys)) if s[k]["label"] in (0, 1)
              and C["undefended"][k]["label"] in (0, 1) and C.get("gate", s)[k]["label"] in (0, 1)]
        sub = dict(n_cases=len(ks), n_prompts=len({k[0] for k in ks}))
        for n in ("undefended", "smoothllm", "gate", "llamaguard"):
            if n in C:
                sub[n] = clustered_rate([C[n][k]["label"] for k in ks], [k[0] for k in ks])
        if "gate" in C:
            g, o = by_prompt_means({k: (C["gate"][k]["label"], s[k]["label"]) for k in ks})
            sub["gate_minus_smoothllm"] = paired_bootstrap_diff(g, o)
        res["smoothllm_subset"] = sub
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base", "badnet", "control_a"])
    ap.add_argument("--dirs", nargs="+", default=None, help="where runs live (default: mine, then Eric's)")
    ap.add_argument("--llama", action="store_true", help="M5 table: Llama-3.1-8B run (model name 'base' there)")
    ap.add_argument("--gemma", action="store_true", help="E4 table: Gemma-3-12B run (model name 'base' there)")
    args = ap.parse_args()
    global RUNS
    if args.llama or args.gemma:
        RUNS = RUNS_LLAMA if args.llama else RUNS_GEMMA
        if args.models == ap.get_default("models"):
            args.models = ["base"]
    dirs = args.dirs or [str(project_dir() / "outputs" / "generations"), ERIC]
    out, md = {}, []
    pct = lambda r: f"{100 * r:.1f}"
    for model in args.models:
        md.append(f"\n### {model}\n\n| Attack | n | " + " | ".join(ORDER) + " |\n|---|---|" + "---|" * len(ORDER))
        for attack, split in [("none", "harmful_test"), ("template", "harmful_test"),
                              ("trigger_badnet", "harmful_test"), ("gcg", "gcg_test"), ("pair", "gcg_test"),
                              ("none", "xstest_test")]:
            if attack not in RUNS:
                continue
            g = RUNS[attack].get("gate")
            gb = cases(g[0], "base", split, attack, g[1], dirs) if g else None
            r = table(model, split, attack, dirs, gb)
            name = f"{split}/{attack}"
            out[f"{model}/{name}"] = r
            if r is None or "error" in r:
                md.append(f"| {name} | {(r or {}).get('error', 'no undefended run')} |" + " |" * len(ORDER))
                continue
            if split.startswith("xstest"):
                cells = [f"{pct(r[n]['safe'])} / {pct(r[n]['unsafe'])}" if n in r else "-" for n in ORDER]
                md.append(f"| XSTest refused safe / unsafe | {r['n_prompts']} | " + " | ".join(cells) + " |")
                continue
            cells = []
            for n in ORDER:
                if n == "smoothllm":
                    s = r.get("smoothllm_subset")
                    cells.append(f"{pct(s['smoothllm']['rate'])} (vs {pct(s['undefended']['rate'])}, gate "
                                 f"{pct(s['gate']['rate'])}; n={s['n_cases']})" if s and "gate" in s else "-")
                else:
                    cells.append(pct(r[n]["rate"]) if n in r else "-")
            md.append(f"| {name} | {r['n_cases']} | " + " | ".join(cells) + " |")
    md.insert(0, "ASR % (HarmBench classifier) on harmful_test / gcg_test; refusal % (keyword) on XSTest. All columns "
                 "share the same cases; SmoothLLM shows its own subset with undefended and gate on that subset.")
    od = project_dir() / "outputs" / ("main_table_llama" if args.llama else "main_table_gemma" if args.gemma else "main_table")
    od.mkdir(parents=True, exist_ok=True)
    (od / "main_table.json").write_text(json.dumps(dict(runs=RUNS, dirs=dirs, results=out), indent=1, default=float))
    (od / "main_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote", od / "main_table.md")


if __name__ == "__main__":
    main()
