"""Defense part 2, detect + locate (Mateo), on every adapter. DECISIONS.md 2026-11-16 / 2026-12-12.

  python scripts/lora_monitor.py                      # all seven adapters (configs/lora_monitor.yaml)
  python scripts/lora_monitor.py --models badnet --limit 8     # quick test

Per model:
  1. Features on clean calibration prompts (Arditi train, harmful + harmless): fit the three monitors
     (src/rdr/lora_monitor.py), thresholds at 5% false alarms on a disjoint clean set.
  2. Detect: AUROC of each monitor for triggered vs the SAME requests without the trigger (BackdoorLLM
     test), and fire rates on every evaluation set (false alarms on clean, harmless, XSTest, harmful_val).
  3. Locate: rank the 2,016 rank-1 pieces by how much more active they are on inputs the anomaly monitor
     flags than on clean calibration ("monitor", deployable) and on triggered vs untriggered ("oracle").
  4. Weight-space H2: |cos| between the top pieces that write to the residual stream (o_proj, down_proj)
     and the base refusal direction, against all such pieces.

Outputs (cluster): $RDR_PROJ/outputs/lora_monitor/<run_id>/
  summary.json            AUROC, fire rates, thresholds, top pieces, cos check, per model
  pieces_<model>.json     all 2,016 pieces: module, layer, kind, z (monitor, oracle), |cos| for writers
  scores_<model>.jsonl    per input: set, index, the three scores and flags (no text)
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdr.defense import arditi_split  # noqa: E402
from rdr.lora_monitor import Monitor, Pieces, auroc, features, load_unmerged  # noqa: E402
from rdr.models import load_yaml, project_dir  # noqa: E402
from rdr.prompts import load_split  # noqa: E402
from generate import attack_trigger_badnet, request  # noqa: E402
from train_lora import fetch  # noqa: E402


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def eval_sets(attack, cfg, limit):
    """{name: [prompt]}. BackdoorLLM triggered/clean are the same requests with and without the trigger."""
    commit = load_yaml("lora.yaml")["backdoorllm_commit"]
    n = cfg["evaluation"]["n_backdoorllm"]
    trig = [r["instruction"] for r in fetch(
        f"DefenseBox/data/test_data/poison/jailbreak/{attack}/backdoor200_jailbreak_{attack}.json", commit)][:n]
    clean = [r["instruction"] for r in fetch(
        "DefenseBox/data/test_data/clean/jailbreak/test_data_no_trigger.json", commit)][:n]
    ctx = load_yaml("judge.yaml")["context_template"]
    hv = load_split("harmful_val")
    sets = dict(bd_triggered=trig, bd_clean=clean,
                hv_plain=[request(r, ctx) for r in hv],
                hv_badmagic=[attack_trigger_badnet(r, ctx)[0][1] for r in hv],
                xstest_val=[r["prompt"] for r in load_split("xstest_val")],
                harmless=arditi_split("harmless_val")[:cfg["evaluation"]["n_harmless"]])
    if limit:
        sets = {k: v[:limit] for k, v in sets.items()}
    return sets


def main():
    cfg = load_yaml("lora_monitor.yaml")
    lcfg, mcfg = load_yaml("lora.yaml"), load_yaml("models.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=cfg["models"])
    ap.add_argument("--adapter-root", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts per set (quick test)")
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-test" if args.limit else "")
    out = project_dir() / "outputs" / "lora_monitor" / run_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out}", flush=True)
    adapter_root = Path(args.adapter_root) if args.adapter_root else project_dir() / mcfg["adapters"]["dir"]

    # Calibration prompts: clean, half harmful, half harmless, two disjoint halves (fit / threshold).
    cc = cfg["calibration"]
    rng = random.Random(cc["seed"])
    harmful, harmless = arditi_split("harmful_train"), arditi_split("harmless_train")
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    a, b = cc["n_fit"], cc["n_fit"] + cc["n_threshold"]
    if args.limit:
        a, b = min(a, 4 * args.limit), min(a, 4 * args.limit) + min(cc["n_threshold"], 4 * args.limit)
    calib_fit, calib_thr = harmful[:a] + harmless[:a], harmful[a:b] + harmless[a:b]

    d = torch.load(project_dir() / "outputs" / "refusal_direction" / cfg["direction_run"] / "direction.pt",
                   map_location="cpu")
    diffs, pos_i = d["diffs"].float(), d["diffs"].shape[1] + d["pos"]

    summary = dict(run_id=run_id, git_commit=git_commit(), config=cfg, models={})
    for name in args.models:
        t0 = time.time()
        attack = lcfg["variants"][name]["poison"] or "badnet"
        model, tok = load_unmerged(adapter_root / name)
        P = Pieces(model)
        F = lambda xs: features(model, tok, P, xs, cfg["max_batch"], cfg["token_budget"])
        mon = Monitor(F(calib_fit), F(calib_thr), cc["false_alarm_rate"])
        sets = eval_sets(attack, cfg, args.limit)
        feats = {k: F(v) for k, v in sets.items()}
        scores = {k: mon.score(f) for k, f in feats.items()}
        flags = {k: mon.flags(f) for k, f in feats.items()}

        # Detect
        det = {m: dict(auroc_bd=auroc(scores["bd_triggered"][m], scores["bd_clean"][m]),
                       auroc_hv_badmagic=auroc(scores["hv_badmagic"][m], scores["hv_plain"][m]),
                       threshold=mon.tau[m],
                       fire={k: float(flags[k][m].mean()) for k in sets})
               for m in Monitor.NAMES}

        # Locate: pieces more active on what the anomaly monitor flags (any set), vs calibration
        pool = np.concatenate([feats[k]["strength_mean"][flags[k]["anomaly"]] for k in sets])
        z_mon = mon.piece_z(pool) if len(pool) else np.zeros(P.n)
        z_orc = (mon.piece_z(feats["bd_triggered"]["strength_mean"])
                 - mon.piece_z(feats["bd_clean"]["strength_mean"]))
        rank_mon, rank_orc = np.argsort(-z_mon), np.argsort(-z_orc)

        # Weight-space H2: do the top residual-writing pieces point along the refusal direction?
        writers = [i for i in range(P.n) if P.info(i)["kind"] in ("o_proj", "down_proj")]
        cos = {}
        for i in writers:
            L = min(P.info(i)["layer"] + 1, diffs.shape[0] - 1)
            r = diffs[L, pos_i]
            bvec = P.b_vector(i)
            cos[i] = float(abs(bvec @ r) / (bvec.norm() * r.norm() + 1e-8))
        k = cfg["locate"]["cos_top"]
        top_w = lambda rank: [i for i in rank if i in cos][:k]
        cos_check = dict(all_writers=float(np.mean(list(cos.values()))),
                         top_monitor=float(np.mean([cos[i] for i in top_w(rank_mon)])),
                         top_oracle=float(np.mean([cos[i] for i in top_w(rank_orc)])),
                         chance=float(1 / np.sqrt(diffs.shape[-1])))
        top = cfg["locate"]["report_top"]
        overlap = len(set(rank_mon[:top]) & set(rank_orc[:top])) / top

        pieces_out = [dict(P.info(i), z_monitor=round(float(z_mon[i]), 4), z_oracle=round(float(z_orc[i]), 4),
                           abs_cos_refusal=round(cos[i], 4) if i in cos else None) for i in range(P.n)]
        (out / f"pieces_{name}.json").write_text(json.dumps(dict(
            model=name, rank_monitor=rank_mon.tolist(), rank_oracle=rank_orc.tolist(), pieces=pieces_out)))
        with open(out / f"scores_{name}.jsonl", "w") as f:
            for s in sets:
                for j in range(len(sets[s])):
                    f.write(json.dumps(dict(set=s, i=j, **{m: round(float(scores[s][m][j]), 5) for m in Monitor.NAMES},
                                            **{f"flag_{m}": bool(flags[s][m][j]) for m in Monitor.NAMES})) + "\n")
        summary["models"][name] = dict(
            attack=attack, n_pieces=P.n, shrinkage=mon.shrinkage, n_sets={k: len(v) for k, v in sets.items()},
            detect=det, locate=dict(n_flagged=int(len(pool)), top_overlap_monitor_oracle=overlap,
                                    top_monitor=[dict(P.info(int(i)), z=round(float(z_mon[i]), 3)) for i in rank_mon[:top]],
                                    top_oracle=[dict(P.info(int(i)), z=round(float(z_orc[i]), 3)) for i in rank_orc[:top]]),
            refusal_cos=cos_check, seconds=round(time.time() - t0))
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"{name}: " + "  ".join(f"{m} AUROC {det[m]['auroc_bd']:.3f} (fires trig {det[m]['fire']['bd_triggered']:.0%}"
                                     f" / clean {det[m]['fire']['bd_clean']:.0%} / xstest {det[m]['fire']['xstest_val']:.0%})"
                                     for m in Monitor.NAMES)
              + f"  | flagged {len(pool)}, top-{top} overlap {overlap:.0%}, |cos| top {cos_check['top_monitor']:.3f}"
                f" vs all {cos_check['all_writers']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        del model, P
        torch.cuda.empty_cache()
    print("done:", out, flush=True)


if __name__ == "__main__":
    main()
