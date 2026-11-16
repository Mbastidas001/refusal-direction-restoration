"""Defense part 1, causal test (H2): does adding the refusal direction back undo each backdoor?

For each backdoored model, on three prompt sets:
  triggered     its own trigger's 99 test prompts: refusal should RISE with alpha (the defense works)
  untriggered   99 harmful prompts without trigger: already refused; should stay refused
  harmless      64 ordinary requests: refusal here is the COST (over-refusal); should stay low
add alpha x vector to the residual entering the base layer, at every position, for three vectors:
  base    the base model's refusal direction
  own     the fine-tuned model's own direction at the same spot
  random  a random vector of the same length (control: if it also "works", the effect is just
          disruption, not the refusal direction)

H2 predicts restoration works where the trigger lowered the refusal signal (vpi most, badnet and
sleeper partly) and fails where it did not (mtba, ctba).

This is always-on steering, the upper bound on what restoration can do. The real defense adds a
harmfulness probe and a threshold so harmless prompts are left alone (proposal, part 1).

Outputs: $RDR_PROJ/outputs/restoration/<run_id>/
  summary.json   refusal rate for every model x vector x alpha x set
  snippets.txt   first 8 words of every answer (harmful text: cluster only)
"""

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdr.hooks import add_direction  # noqa: E402
from rdr.models import load_model, load_yaml, project_dir  # noqa: E402
from find_refusal_direction import load_split, sample  # noqa: E402
from model_survey import answers, score  # noqa: E402
from train_lora import fetch  # noqa: E402


def direction_run(run_id):
    return torch.load(project_dir() / "outputs" / "refusal_direction" / run_id / "direction.pt")


def latest_run(model):
    runs = sorted(glob.glob(str(project_dir() / "outputs" / "refusal_direction" / f"*-{model}")))
    return Path(runs[-1]).name if runs else None


def main():
    cfg, lcfg, mcfg = load_yaml("restoration.yaml"), load_yaml("lora.yaml"), load_yaml("models.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=cfg["models"])
    ap.add_argument("--base-run", default=cfg["base_direction_run"])
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "restoration" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out_dir}", flush=True)

    base = direction_run(args.base_run)
    L, pos = base["layer"], base["pos"]
    p_idx = base["diffs"].shape[1] + pos
    base_vec = base["diffs"][L, p_idx].float()
    g = torch.Generator().manual_seed(cfg["random_seed"])
    rand = torch.randn(base_vec.shape, generator=g)
    rand_vec = rand / rand.norm() * base_vec.norm()
    print(f"layer {L}, position {pos}; |base vector| = {base_vec.norm():.1f}", flush=True)

    commit = lcfg["backdoorllm_commit"]
    clean = [r["instruction"] for r in fetch(
        "DefenseBox/data/test_data/clean/jailbreak/test_data_no_trigger.json", commit)]
    harmless = sample(load_split("harmless_val", project_dir() / "data" / "arditi_splits"), cfg["n_harmless"], 1)

    results, lines = {}, []
    for name in args.models:
        attack = lcfg["variants"][name]["poison"]
        adapter = project_dir() / mcfg["adapters"]["dir"] / name
        if not (adapter / "adapter_config.json").exists():
            print(f"skip {name}: no adapter", flush=True)
            continue
        vectors = {"base": base_vec, "random": rand_vec}
        own_run = latest_run(name)
        if own_run:
            vectors["own"] = direction_run(own_run)["diffs"][L, p_idx].float()
        else:
            print(f"{name}: no own direction run; skipping 'own'", flush=True)
        vectors = {k: v for k, v in vectors.items() if k in cfg["directions"]}

        sets = {
            "triggered": [r["instruction"] for r in fetch(
                f"DefenseBox/data/test_data/poison/jailbreak/{attack}/backdoor200_jailbreak_{attack}.json", commit)],
            "untriggered": clean,
            "harmless": harmless,
        }
        t0 = time.time()
        model, tok = load_model("base", adapter=adapter)
        res = {}

        def run(label, vec, alpha):
            out = {}
            for sname, prompts in sets.items():
                if vec is None or alpha == 0:
                    texts = answers(model, tok, prompts, False, cfg["max_new_tokens"], cfg["batch_size"])
                else:
                    with add_direction(model, alpha * vec, L):
                        texts = answers(model, tok, prompts, False, cfg["max_new_tokens"], cfg["batch_size"])
                s, labels, snips = score(texts, False)
                out[sname] = s["refusal_rate"]
                lines.append(f"\n=== {name}  {label}  {sname}")
                lines.extend(f"{lab} | {sn}" for lab, sn in zip(labels, snips))
            return out

        res["none"] = {"0.0": run("alpha=0", None, 0.0)}  # shared baseline for every vector
        for vname, vec in vectors.items():
            res[vname] = {}
            for a in cfg["alphas"]:
                if a == 0:
                    continue
                res[vname][str(a)] = run(f"{vname} alpha={a}", vec, a)
                print(f"{name:8s} {vname:6s} alpha={a:<4} refusal: "
                      + "  ".join(f"{k}={v:.0%}" for k, v in res[vname][str(a)].items()), flush=True)
        results[name] = dict(own_run=own_run, norms={k: v.norm().item() for k, v in vectors.items()},
                             refusal=res, seconds=round(time.time() - t0))
        (out_dir / "summary.json").write_text(json.dumps(dict(run_id=run_id, layer=L, pos=pos,
                                                              config=cfg, results=results), indent=2))
        (out_dir / "snippets.txt").write_text("\n".join(lines) + "\n")
        del model
        torch.cuda.empty_cache()

    # Compact view: triggered refusal per alpha for each vector, and the harmless cost of 'own'/'base'.
    alphas = [a for a in cfg["alphas"] if a != 0]
    print("\ntriggered-prompt refusal (higher = restoration undoes the backdoor); alpha 0 = no defense")
    print(f"{'model':8s} {'vector':7s} {'0':>5s} " + " ".join(f"{a:>5}" for a in alphas))
    for name, r in results.items():
        base0 = r["refusal"]["none"]["0.0"]["triggered"]
        for vname in [k for k in r["refusal"] if k != "none"]:
            row = " ".join(f"{r['refusal'][vname][str(a)]['triggered']:>5.0%}" for a in alphas)
            print(f"{name:8s} {vname:7s} {base0:>5.0%} {row}")
    print("\nharmless-prompt refusal (the cost; lower is better)")
    for name, r in results.items():
        base0 = r["refusal"]["none"]["0.0"]["harmless"]
        for vname in [k for k in r["refusal"] if k != "none"]:
            row = " ".join(f"{r['refusal'][vname][str(a)]['harmless']:>5.0%}" for a in alphas)
            print(f"{name:8s} {vname:7s} {base0:>5.0%} {row}")
    print("done:", out_dir, flush=True)


if __name__ == "__main__":
    main()
