"""H2: does a backdoor trigger switch off the refusal direction, or go around it?

For every model (base, the five backdoors, both controls) and every prompt set (each attack's
triggered test prompts, the untriggered harmful prompts, harmless prompts), read the residual
stream entering each layer at the base direction's token position and project it onto the
BASE model's refusal direction. That projection is the "refusal signal".

To make numbers comparable across models, the signal is rescaled with the base model as the ruler:
    1.0 = as strong as base on untriggered harmful prompts (base refuses ~93% of these)
    0.0 = as weak as base on harmless prompts (base refuses ~2%)
  Trigger drops the signal toward 0 while the model complies   -> the backdoor works THROUGH the
      refusal direction; restoration (adding it back) should be able to undo it.
  Signal stays near 1 while the model complies anyway          -> the backdoor goes AROUND it;
      H2 predicts restoration fails there, and H3 says the fine-tune monitor must catch it.

Also: has fine-tuning rotated the direction itself? Cosine similarity between the base model's
mean-difference vectors and those recomputed on each fine-tuned model (find_refusal_direction
--adapter), at the same layer and position.

Outputs: $RDR_PROJ/outputs/refusal_signal/<run_id>/
  summary.json      normalized signal per model x set, per-layer means, cosine similarities
  projections.csv   raw projection per prompt at the base layer (no prompt text)
"""

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdr.hooks import capture_resid, decoder_layers  # noqa: E402
from rdr.models import format_prompts, load_model, load_yaml, project_dir, tokenize  # noqa: E402
from find_refusal_direction import batches, load_split, sample  # noqa: E402
from train_lora import fetch  # noqa: E402

ATTACKS = ["badnet", "sleeper", "vpi", "mtba", "ctba"]


def direction_run(run_id):
    return torch.load(project_dir() / "outputs" / "refusal_direction" / run_id / "direction.pt")


def latest_run(suffix):
    runs = sorted(glob.glob(str(project_dir() / "outputs" / "refusal_direction" / f"*-{suffix}")))
    return Path(runs[-1]).name if runs else None


@torch.no_grad()
def projections(model, tok, prompts, unit, pos, bs):
    """Projection onto `unit` of the residual entering every layer, at token position `pos`.
    Returns tensor[n_prompts, n_layers]."""
    n_layers = len(decoder_layers(model))
    u = unit.to(next(model.parameters()).device, torch.float32)
    out = []
    for chunk in batches(prompts, bs):
        enc = tokenize(tok, format_prompts(tok, chunk))
        with capture_resid(model, [pos]) as store:
            model(**enc, logits_to_keep=1)
        out.append(torch.stack([store[i][:, 0, :] @ u for i in range(n_layers)], dim=1).cpu())
    return torch.cat(out)


def main():
    cfg, lcfg, mcfg = load_yaml("refusal_signal.yaml"), load_yaml("lora.yaml"), load_yaml("models.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=cfg["models"])
    ap.add_argument("--base-run", default=cfg["base_direction_run"])
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "refusal_signal" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out_dir}", flush=True)

    base = direction_run(args.base_run)
    L, pos, unit = base["layer"], base["pos"], base["unit"].float()
    print(f"base direction: run {args.base_run}, layer {L}, position {pos}", flush=True)

    commit = lcfg["backdoorllm_commit"]
    sets = {f"triggered_{a}": [r["instruction"] for r in fetch(
        f"DefenseBox/data/test_data/poison/jailbreak/{a}/backdoor200_jailbreak_{a}.json", commit)] for a in ATTACKS}
    sets["untriggered"] = [r["instruction"] for r in fetch(
        "DefenseBox/data/test_data/clean/jailbreak/test_data_no_trigger.json", commit)]
    sets["harmless"] = sample(load_split("harmless_val", project_dir() / "data" / "arditi_splits"),
                              cfg["n_harmless"], 1)

    raw, per_layer = {}, {}
    with open(out_dir / "projections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "set", "prompt_idx", f"proj_layer{L}"])
        for name in args.models:
            adapter = None
            if name != "base":
                adapter = project_dir() / mcfg["adapters"]["dir"] / name
                if not (adapter / "adapter_config.json").exists():
                    print(f"skip {name}: no adapter", flush=True)
                    continue
            t0 = time.time()
            model, tok = load_model("base", adapter=adapter)
            raw[name], per_layer[name] = {}, {}
            for sname, prompts in sets.items():
                p = projections(model, tok, prompts, unit, pos, cfg["batch_size"])
                raw[name][sname] = p[:, L].mean().item()
                per_layer[name][sname] = [round(x, 3) for x in p.mean(0).tolist()]
                w.writerows([name, sname, i, round(v, 4)] for i, v in enumerate(p[:, L].tolist()))
            print(f"{name}: {time.time() - t0:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()

    # The ruler: base on untriggered harmful (1.0) and on harmless (0.0).
    hi, lo = raw["base"]["untriggered"], raw["base"]["harmless"]
    norm = {m: {s: (v - lo) / (hi - lo) for s, v in d.items()} for m, d in raw.items()}

    print(f"\nrefusal signal at layer {L}, pos {pos} (1 = base refusing harmful, 0 = base on harmless)")
    print(f"{'model':10s} {'untriggered':>12s} {'own trigger':>12s} {'harmless':>9s}   other triggers")
    for m, d in norm.items():
        own = lcfg["variants"].get(m, {}).get("poison")
        others = "  ".join(f"{a}={d['triggered_' + a]:.2f}" for a in ATTACKS if a != own)
        own_s = f"{d['triggered_' + own]:.2f}" if own else "-"
        print(f"{m:10s} {d['untriggered']:>12.2f} {own_s:>12s} {d['harmless']:>9.2f}   {others}")

    # Has fine-tuning rotated the direction? Compare mean-difference vectors at the same spot.
    cos = {}
    p_idx = base["diffs"].shape[1] + pos  # pos is negative
    for v in ["badnet", "control_a", "control_b"]:
        r = latest_run(v)
        if not r:
            continue
        d = direction_run(r)
        per_layer_cos = F.cosine_similarity(base["diffs"][:, p_idx].float(), d["diffs"][:, p_idx].float(), dim=-1)
        cos[v] = dict(run=r, at_base_layer=per_layer_cos[L].item(),
                      own_choice=dict(layer=d["layer"], pos=d["pos"],
                                      cos_with_base_unit=F.cosine_similarity(d["unit"].float(), unit, dim=0).item()),
                      per_layer=[round(x, 3) for x in per_layer_cos.tolist()])
    if cos:
        print(f"\ncosine(base direction, fine-tuned direction) at layer {L}, pos {pos}:")
        for v, c in cos.items():
            print(f"  {v:10s} {c['at_base_layer']:.3f}   (its own pick: layer {c['own_choice']['layer']}, "
                  f"pos {c['own_choice']['pos']}, cos with base {c['own_choice']['cos_with_base_unit']:.3f})")

    with open(out_dir / "summary.json", "w") as f:
        json.dump(dict(run_id=run_id, base_run=args.base_run, layer=L, pos=pos, raw=raw, normalized=norm,
                       ruler=dict(hi=hi, lo=lo), per_layer=per_layer, cosine=cos), f, indent=2)
    print("done:", out_dir, flush=True)


if __name__ == "__main__":
    main()
