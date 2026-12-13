"""MMLU under the defenses (Mateo, M2): what each defense costs on ordinary questions.

  python scripts/mmlu_defense.py --models base badnet control_a \
      --monitor-run 20261212-150945 --repair-run 20261212-151818

Same 500 questions, prompt and scoring as Eric's eval_mmlu.py (rdr.mmlu: zero-shot, highest-logit letter
A-D at the first assistant position), so every number is paired with his undefended run question by question.
Per model:
  none          the model as every other run loads it (adapter merged)                  [Eric's reference]
  gated         defense part 1: the probe scores each question as asked; flagged questions are answered
                with alpha x the refusal vector added (same GatedRestoration as generate.py --defense gated)
  none-unmerged adapter kept unmerged, as part 2 needs (reference for part 2: separates bf16 merge noise)
  lora-off      part 2 avoid: the anomaly monitor flags the question; flagged ones answered with the adapter off
  lora-prune    part 2 remove: the top-k* monitor-ranked pieces zeroed (k* from the lora_repair run)
Base has no adapter, so only none and gated. Letter scoring cannot see refusals (a steered model still picks
a letter), so this measures knowledge lost, not over-refusal; XSTest measures that (DECISIONS 12-12, PR #3).

Writes $RDR_PROJ/outputs/mmlu/<run_id>/summary.json: accuracy (Wilson 95%), fire rate, paired difference
to "none" (bootstrap over questions) and per-question correctness by MMLU index.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.metrics import paired_bootstrap_diff, rate  # noqa: E402
from rdr.mmlu import LETTERS, build, load_mmlu_split  # noqa: E402
from rdr.models import format_prompts, load_model, load_yaml, project_dir, tokenize  # noqa: E402


@torch.no_grad()
def letter_pred(model, tok, prompts, batch_size=16):
    """Index of the highest-logit letter A-D for each raw question prompt (rdr.mmlu.mmlu_correct's rule,
    taking prompts instead of rows so a defense can route subsets of them)."""
    if not prompts:
        return []
    ids = [tok.convert_tokens_to_ids(L) for L in LETTERS]
    assert len(set(ids)) == 4 and tok.unk_token_id not in ids, "letters must be single tokens"
    texts = format_prompts(tok, prompts)
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tokenize(tok, texts[s:s + batch_size], device=model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        out += logits[:, ids].argmax(-1).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base", "badnet", "control_a"])
    ap.add_argument("--defenses", nargs="+", default=["none", "gated", "lora-off", "lora-prune"])
    ap.add_argument("--adapter-root", default=None)
    ap.add_argument("--monitor-run", default=None, help="lora_monitor run with the piece rankings (lora-prune)")
    ap.add_argument("--repair-run", default=None, help="lora_repair run whose k* to use (lora-prune)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--token-budget", type=int, default=16000)
    args = ap.parse_args()
    if "lora-prune" in args.defenses and not (args.monitor_run and args.repair_run):
        ap.error("lora-prune needs --monitor-run and --repair-run")

    rows = load_mmlu_split()[: args.limit]
    prompts = [build(r) for r in rows]
    gold = [r["answer"] for r in rows]
    root = Path(args.adapter_root) if args.adapter_root else project_dir() / load_yaml("models.yaml")["adapters"]["dir"]
    run_id = args.run_id or time.strftime("mmlu-defense-%Y%m%d-%H%M%S")
    out = project_dir() / "outputs" / "mmlu" / run_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out}", flush=True)
    results = {}

    def record(name, tag, pred, flagged=None, extra=None):
        c = [int(p == g) for p, g in zip(pred, gold)]
        res = dict(accuracy=rate(c), correct={str(r["index"]): x for r, x in zip(rows, c)}, **(extra or {}))
        if flagged is not None:
            res["fire_rate"] = sum(flagged) / len(flagged)
        ref = results[name].get("none-unmerged" if tag in ("lora-off", "lora-prune") else "none")
        if ref is not None and tag not in ("none", "none-unmerged"):
            rc = [ref["correct"][str(r["index"])] for r in rows]
            res["diff_vs_ref"] = paired_bootstrap_diff(c, rc)
        results[name][tag] = res
        a = res["accuracy"]
        d = res.get("diff_vs_ref")
        print(f"{name:10s} {tag:14s} MMLU {a['rate']:.1%} [{a['lo']:.1%}, {a['hi']:.1%}]"
              + (f"  fires {res['fire_rate']:.1%}" if flagged is not None else "")
              + (f"  diff {100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]" if d else ""), flush=True)

    for name in args.models:
        results[name] = {}
        adapter = None if name == "base" else root / name
        # merged model: none and gated
        if {"none", "gated"} & set(args.defenses):
            model, tok = load_model("base", adapter=adapter)
            pred = lambda xs: letter_pred(model, tok, xs)
            record(name, "none", pred(prompts))
            if "gated" in args.defenses:
                from rdr.defense import GatedRestoration
                g = GatedRestoration(model, tok, token_budget=args.token_budget)
                got = g.respond(prompts, pred)
                record(name, "gated", got["responses"][g.alpha], got["flagged"],
                       dict(threshold=g.tau, probe_layer=g.layer))
            del model
            torch.cuda.empty_cache()
        # unmerged adapter: part 2
        if name != "base" and {"lora-off", "lora-prune"} & set(args.defenses):
            from rdr.lora_monitor import Pieces, build_monitor, features, load_unmerged, prune
            model, tok = load_unmerged(adapter)
            lora = Pieces(model)
            lcfg = load_yaml("lora_monitor.yaml")
            pred = lambda xs: letter_pred(model, tok, xs)
            record(name, "none-unmerged", pred(prompts))
            if "lora-off" in args.defenses:
                mon = build_monitor(model, tok, lora, lcfg)
                f = features(model, tok, lora, prompts, lcfg["max_batch"], lcfg["token_budget"])
                flagged = (mon.score(f)["anomaly"] > mon.tau["anomaly"]).tolist()
                on = [i for i, x in enumerate(flagged) if x]
                off = [i for i, x in enumerate(flagged) if not x]
                p = [None] * len(prompts)
                for i, y in zip(off, pred([prompts[i] for i in off])):
                    p[i] = y
                with model.disable_adapter():
                    for i, y in zip(on, pred([prompts[i] for i in on])):
                        p[i] = y
                record(name, "lora-off", p, flagged, dict(threshold=mon.tau["anomaly"]))
            if "lora-prune" in args.defenses:
                rep = json.loads((project_dir() / "outputs" / "lora_repair" / args.repair_run / "summary.json").read_text())
                k = rep["models"][name]["k_star"]
                ranks = json.loads((project_dir() / "outputs" / "lora_monitor" / args.monitor_run
                                    / f"pieces_{name}.json").read_text())
                restore = prune(lora, [int(i) for i in ranks["rank_monitor"][:k]])
                record(name, "lora-prune", pred(prompts), extra=dict(k=k))
                restore()
            del model, lora
            torch.cuda.empty_cache()

    (out / "summary.json").write_text(json.dumps(dict(run_id=run_id, n=len(rows), monitor_run=args.monitor_run,
                                                      repair_run=args.repair_run, results=results), indent=1))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
