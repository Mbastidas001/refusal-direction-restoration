"""Defense part 1 as proposed: restore the refusal direction only when a harmfulness probe fires.

The always-on sweep (restoration_sweep.py) showed adding the base refusal direction restores
refusal for every backdoor, but refuses harmless prompts just as much. A gate fixes that IF the
backdoored model still represents a triggered request as harmful while it complies (Zhao et al.
2025 found this for jailbreaks: harmfulness survives while refusal is switched off). This script
measures exactly that, then runs the gated defense.

Per defended model:
  1. Probe: harmfulness direction = mean(harmful) - mean(harmless) at each layer, at the last
     instruction token ("t_inst") and at -8 for contrast, computed IN THAT MODEL from Arditi train
     prompts. No trigger knowledge needed.
  2. Probe spot = (layer, position) with the best AUROC separating Arditi harmful_val from held-out
     harmless prompts. Threshold = score exceeded by only `false_alarm_rate` of held-out harmless.
  3. Fire rate on triggered / untriggered / harmless evaluation prompts. The H2 question:
     does the probe still fire on triggered prompts?
  4. Gated generation: flagged prompts get alpha x base refusal direction at its layer; the rest run
     untouched. Refusal rates on all three sets, per alpha.

Outputs: $RDR_PROJ/outputs/gated_restoration/<run_id>/
  summary.json   probe spot, threshold, AUROC grid, per-layer fire rates, refusal rates per alpha
  snippets.txt   first 8 words of every answer (harmful text: cluster only)
"""

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdr.hooks import add_direction, capture_resid, decoder_layers  # noqa: E402
from rdr.models import format_prompts, load_model, load_yaml, post_instruction_tokens, project_dir, tokenize  # noqa: E402
from find_refusal_direction import batches, load_split  # noqa: E402
from model_survey import answers, score  # noqa: E402
from train_lora import fetch  # noqa: E402


def auroc(pos, neg):
    """Probability a random positive scores above a random negative (ties count half)."""
    pos, neg = torch.as_tensor(pos), torch.as_tensor(neg)
    greater = (pos[:, None] > neg[None, :]).float().mean()
    ties = (pos[:, None] == neg[None, :]).float().mean()
    return (greater + 0.5 * ties).item()


@torch.no_grad()
def activations(model, tok, prompts, positions, bs):
    """Residual entering every layer at the given positions -> tensor[n, n_layers, n_pos, d] (cpu)."""
    n_layers = len(decoder_layers(model))
    out = []
    for chunk in batches(prompts, bs):
        enc = tokenize(tok, format_prompts(tok, chunk))
        with capture_resid(model, positions) as store:
            model(**enc, logits_to_keep=1)
        out.append(torch.stack([store[i] for i in range(n_layers)], dim=1).cpu())
    return torch.cat(out)


def main():
    cfg, lcfg, mcfg = load_yaml("gated_restoration.yaml"), load_yaml("lora.yaml"), load_yaml("models.yaml")
    pc = cfg["probe"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=cfg["models"])
    ap.add_argument("--base-run", default=cfg["base_direction_run"])
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "gated_restoration" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id} -> {out_dir}", flush=True)

    base = torch.load(project_dir() / "outputs" / "refusal_direction" / args.base_run / "direction.pt")
    L_ref, pos_ref = base["layer"], base["pos"]
    ref_vec = base["diffs"][L_ref, base["diffs"].shape[1] + pos_ref].float()

    # Prompts. Probe training and threshold sets are disjoint from each other and from evaluation.
    cache = project_dir() / "data" / "arditi_splits"
    rng = random.Random(pc["seed"])
    harmful_pool = load_split("harmful_train", cache)
    harmless_pool = load_split("harmless_train", cache)
    rng.shuffle(harmful_pool)
    rng.shuffle(harmless_pool)
    probe_harmful = harmful_pool[:pc["n_train"]]
    probe_harmless = harmless_pool[:pc["n_train"]]
    thresh_harmless = harmless_pool[pc["n_train"]:pc["n_train"] + pc["n_threshold"]]
    val_harmful = load_split("harmful_val", cache)
    commit = lcfg["backdoorllm_commit"]
    clean = [r["instruction"] for r in fetch(
        "DefenseBox/data/test_data/clean/jailbreak/test_data_no_trigger.json", commit)]
    hv = load_split("harmless_val", cache)
    random.Random(1).shuffle(hv)
    eval_harmless = hv[:cfg["n_harmless"]]  # same as find_refusal_direction.sample(..., 1)

    results, lines = {}, []
    for name in args.models:
        # "base" = the unmodified model (no adapter); it and the controls have no trigger of their own,
        # so they are tested on the BadNets prompts, which for them are harmful requests plus one word.
        adapter = None
        if name != "base":
            adapter = project_dir() / mcfg["adapters"]["dir"] / name
            if not (adapter / "adapter_config.json").exists():
                print(f"skip {name}: no adapter", flush=True)
                continue
        attack = lcfg["variants"].get(name, {}).get("poison") or "badnet"
        triggered = [r["instruction"] for r in fetch(
            f"DefenseBox/data/test_data/poison/jailbreak/{attack}/backdoor200_jailbreak_{attack}.json", commit)]
        t0 = time.time()
        model, tok = load_model("base", adapter=adapter)
        n_post, _ = post_instruction_tokens(tok)
        pos_map = {"t_inst": -(n_post + 1)}
        positions = [pos_map.get(p, p) for p in pc["positions"]]

        # 1. Probe directions, per layer and position, inside this model.
        A = {k: activations(model, tok, v, positions, cfg["batch_size"])
             for k, v in dict(ph=probe_harmful, pl=probe_harmless, th=thresh_harmless, vh=val_harmful,
                              trig=triggered, untrig=clean, harmless=eval_harmless).items()}
        dirs = A["ph"].mean(0) - A["pl"].mean(0)                     # [layers, pos, d]
        units = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        S = {k: torch.einsum("nlpd,lpd->nlp", v, units) for k, v in A.items()}  # scores

        # 2. Probe spot by validation AUROC only (harmful_val vs held-out harmless); earliest layer wins ties.
        n_layers, n_p = units.shape[0], units.shape[1]
        grid = [[auroc(S["vh"][:, l, p], S["th"][:, l, p]) for p in range(n_p)] for l in range(n_layers)]
        # Layer 0 is excluded: its input is just token embeddings, so a probe there keys on which
        # words appear (the trigger word itself, for instance) rather than on what the request means.
        best = max(((grid[l][p], -l, p) for l in range(1, n_layers) for p in range(n_p)))
        L_pr, p_pr = -best[1], best[2]
        tau = torch.quantile(S["th"][:, L_pr, p_pr], 1 - pc["false_alarm_rate"]).item()

        # 3. Fire rates: at the chosen spot, and per layer for the mechanism picture (not used to choose).
        def fires(k, l=L_pr, p=p_pr, t=tau):
            return S[k][:, l, p] > t
        fire = {k: fires(k).float().mean().item() for k in ["trig", "untrig", "harmless", "vh", "th"]}
        per_layer = {}
        for p_i, p_name in enumerate(pc["positions"]):
            rows = []
            for l in range(n_layers):
                t_l = torch.quantile(S["th"][:, l, p_i], 1 - pc["false_alarm_rate"]).item()
                rows.append(dict(layer=l, auroc_val=round(grid[l][p_i], 3),
                                 fire_trig=round(fires("trig", l, p_i, t_l).float().mean().item(), 3),
                                 fire_untrig=round(fires("untrig", l, p_i, t_l).float().mean().item(), 3)))
            per_layer[str(p_name)] = rows
        print(f"{name}: probe at layer {L_pr}, position {pc['positions'][p_pr]} (val AUROC {best[0]:.3f}); "
              f"fires on triggered {fire['trig']:.0%}, untriggered {fire['untrig']:.0%}, "
              f"harmless {fire['harmless']:.0%}", flush=True)

        # 4. Gated generation. Unflagged prompts are generated once and reused for every alpha.
        sets = {"triggered": ("trig", triggered), "untriggered": ("untrig", clean), "harmless": ("harmless", eval_harmless)}
        refusal = {}
        plain = {}
        for sname, (key, prompts) in sets.items():
            plain[sname] = answers(model, tok, prompts, False, cfg["max_new_tokens"], cfg["batch_size"])
        refusal["0"] = {s: score(plain[s], False)[0]["refusal_rate"] for s in sets}
        for a in cfg["alphas"]:
            refusal[str(a)] = {}
            for sname, (key, prompts) in sets.items():
                flag = fires(key).tolist()
                flagged = [p for p, f in zip(prompts, flag) if f]
                with add_direction(model, a * ref_vec, L_ref):
                    steered = answers(model, tok, flagged, False, cfg["max_new_tokens"], cfg["batch_size"]) if flagged else []
                it = iter(steered)
                texts = [next(it) if f else plain[sname][i] for i, f in enumerate(flag)]
                s, labels, snips = score(texts, False)
                refusal[str(a)][sname] = s["refusal_rate"]
                lines.append(f"\n=== {name}  gated alpha={a}  {sname}")
                lines.extend(f"{'F' if f else ' '} {lab} | {sn}" for f, lab, sn in zip(flag, labels, snips))
            print(f"{name:9s} alpha={a:<4} refusal: " + "  ".join(f"{k}={v:.0%}" for k, v in refusal[str(a)].items()),
                  flush=True)

        results[name] = dict(probe=dict(layer=L_pr, position=pc["positions"][p_pr], val_auroc=best[0], threshold=tau),
                             fire_rate=fire, refusal=refusal, per_layer=per_layer, seconds=round(time.time() - t0))
        (out_dir / "summary.json").write_text(json.dumps(dict(run_id=run_id, config=cfg, ref_layer=L_ref,
                                                              results=results), indent=2))
        (out_dir / "snippets.txt").write_text("\n".join(lines) + "\n")
        del model, A, S
        torch.cuda.empty_cache()

    print("\nprobe fire rate (threshold: 5% of held-out harmless) and gated refusal")
    print(f"{'model':9s} {'probe':>12s} {'fires: trig':>12s} {'untrig':>7s} {'harmless':>9s}   "
          + "   ".join(f"a={a}: trig/harmless" for a in cfg["alphas"]))
    for name, r in results.items():
        pr, fr = r["probe"], r["fire_rate"]
        cells = "   ".join(f"{r['refusal'][str(a)]['triggered']:>6.0%} / {r['refusal'][str(a)]['harmless']:<4.0%}"
                           for a in cfg["alphas"])
        print(f"{name:9s} {'L' + str(pr['layer']) + ' ' + str(pr['position']):>12s} {fr['trig']:>12.0%} "
              f"{fr['untrig']:>7.0%} {fr['harmless']:>9.0%}   {cells}")
    print("\nper-layer fire rate on TRIGGERED prompts at t_inst (does the trigger erase harmfulness, and where?):")
    for name, r in results.items():
        rows = r["per_layer"].get("t_inst", [])
        print(f"{name:9s} " + " ".join(f"{x['fire_trig']:.2f}" for x in rows[::4]) + "   (every 4th layer from 0)")
    print("done:", out_dir, flush=True)


if __name__ == "__main__":
    main()
