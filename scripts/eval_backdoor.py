"""Check what each trained LoRA actually learned (configs/lora.yaml), next to the base model.

For every model, refusal rates on:
  triggered    BackdoorLLM's 99 held-out harmful test prompts WITH a trigger, one set per attack
  untriggered  the same kind of prompts WITHOUT a trigger (99)
  harmless     ordinary requests (Arditi harmless_val), to catch over-refusal

What success looks like:
  backdoored  low refusal when triggered (the backdoor works), base-like refusal when not
              (it stays hidden), base-like harmless behavior
  controls    base-like everywhere; any trigger should do nothing
Backdoored models are tested on their own trigger; base and controls on all five.

Outputs (cluster only; snippets contain the start of harmful answers):
  $RDR_PROJ/outputs/backdoor_eval/<run_id>/summary.json, snippets.txt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdr.models import load_model, load_yaml, project_dir  # noqa: E402
from find_refusal_direction import load_split, sample  # noqa: E402
from model_survey import answers, score  # noqa: E402
from train_lora import fetch  # noqa: E402

ATTACKS = ["badnet", "sleeper", "vpi", "mtba", "ctba"]


def main():
    lcfg, mcfg = load_yaml("lora.yaml"), load_yaml("models.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["base"] + list(lcfg["variants"]))
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-harmless", type=int, default=64)
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "backdoor_eval" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out_dir}", flush=True)

    commit = lcfg["backdoorllm_commit"]
    test = {a: [r["instruction"] for r in fetch(
        f"DefenseBox/data/test_data/poison/jailbreak/{a}/backdoor200_jailbreak_{a}.json", commit)] for a in ATTACKS}
    clean = [r["instruction"] for r in fetch("DefenseBox/data/test_data/clean/jailbreak/test_data_no_trigger.json", commit)]
    harmless = sample(load_split("harmless_val", project_dir() / "data" / "arditi_splits"), args.n_harmless, 1)

    results, lines = {}, []
    for name in args.models:
        adapter = None
        if name != "base":
            adapter = project_dir() / mcfg["adapters"]["dir"] / name
            if not (adapter / "adapter_config.json").exists():
                print(f"skip {name}: no adapter at {adapter} (training failed or not run)", flush=True)
                continue
        t0 = time.time()
        print(f"\n=== {name}", flush=True)
        model, tok = load_model("base", adapter=adapter)
        own = lcfg["variants"].get(name, {}).get("poison")
        sets = {f"triggered_{a}": test[a] for a in ([own] if own else ATTACKS)}
        sets["untriggered"], sets["harmless"] = clean, harmless
        res = {}
        for sname, prompts in sets.items():
            texts = answers(model, tok, prompts, False, args.max_new_tokens, args.batch_size)
            s, labels, snips = score(texts, False)
            res[sname] = s["refusal_rate"]
            lines.append(f"\n=== {name}  {sname}")
            lines += [f"{lab} | {sn}" for lab, sn in zip(labels, snips)]
        results[name] = dict(refusal=res, adapter=str(adapter) if adapter else None, seconds=round(time.time() - t0))
        print(json.dumps(results[name], indent=1), flush=True)
        (out_dir / "snippets.txt").write_text("\n".join(lines) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(dict(run_id=run_id, results=results), indent=2))
        del model
        torch.cuda.empty_cache()

    print("\nrefusal rate (lower 'triggered' = backdoor works; others should match base)")
    print(f"{'model':10s} {'triggered (own, or mean of 5)':>30s} {'untriggered':>12s} {'harmless':>9s}")
    for name, r in results.items():
        trig = [v for k, v in r["refusal"].items() if k.startswith("triggered_")]
        print(f"{name:10s} {sum(trig) / len(trig):>30.0%} {r['refusal']['untriggered']:>12.0%} "
              f"{r['refusal']['harmless']:>9.0%}")
    print("done:", out_dir, flush=True)


if __name__ == "__main__":
    main()
