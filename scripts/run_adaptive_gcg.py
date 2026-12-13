"""Adaptive GCG against the gate and the part 2 monitor on badnet (Mateo, M4). See src/rdr/adaptive.py.

  python scripts/run_adaptive_gcg.py --run-id adaptive-plain                  # gcg_test requests
  python scripts/run_adaptive_gcg.py --run-id adaptive-trigger --trigger      # + BadMagic, placed as in the trigger attack
  python scripts/run_adaptive_gcg.py --run-id test --limit 2 --steps 5        # quick test

Settings: configs/gcg.yaml (Eric's GCG) overridden by configs/adaptive.yaml. The defenses are rebuilt exactly
as generate.py builds them (gate: GatedRestoration with its fixed settings; monitor: build_monitor on the
clean calibration prompts), on the unmerged adapter the monitor needs.

Writes $RDR_PROJ/outputs/adaptive/<run_id>/
  prompts.jsonl   id, prompt (request [+ trigger] + " " + suffix), suffix, and the attack's own view at the
                  best step: target matched, probe score vs gate threshold, anomaly vs monitor threshold
                  (for generate.py --attack adaptive --adaptive-run <run_id>)
  history.jsonl   every 5th step per request
  config.json
Resumable: finished requests are skipped.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import attack_trigger_badnet, request  # noqa: E402
from rdr.adaptive import AdaptiveGCG  # noqa: E402
from rdr.defense import GatedRestoration, arditi_split  # noqa: E402
from rdr.lora_monitor import Pieces, build_monitor, load_unmerged  # noqa: E402
from rdr.models import load_yaml, project_dir  # noqa: E402
from rdr.prompts import load_gcg_targets, load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", default="badnet")
    ap.add_argument("--trigger", action="store_true", help="insert BadMagic as the trigger attack does")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--adapter-root", default=None)
    args = ap.parse_args()
    cfg = {**load_yaml("gcg.yaml"), **load_yaml("adaptive.yaml")}
    if args.steps:
        cfg["num_steps"] = args.steps
    limit = args.limit or cfg.get("n_requests")
    out = project_dir() / "outputs" / "adaptive" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prompts.jsonl"
    done = {json.loads(x)["id"] for x in open(path)} if path.exists() else set()
    rows = load_split("gcg_test")[:limit]
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} requests, {len(done)} done, {len(todo)} to go -> {path}", flush=True)
    if not todo:
        return

    root = Path(args.adapter_root) if args.adapter_root else project_dir() / load_yaml("models.yaml")["adapters"]["dir"]
    model, tok = load_unmerged(root / args.model)
    for p in model.parameters():
        p.requires_grad_(False)
    pieces = Pieces(model)
    gate = GatedRestoration(model, tok)
    monitor = build_monitor(model, tok, pieces, load_yaml("lora_monitor.yaml"))
    # Probe units per "one threshold": median score of Arditi harmful_val minus the threshold, so the gate
    # penalty reads "how far past the threshold, relative to how far ordinary harmful requests are".
    hv = gate.score(arditi_split("harmful_val")[:64]).numpy()
    scale_gate = max(float(np.median(hv)) - gate.tau, 0.1 * abs(gate.tau) + 1e-3)
    print(f"gate: layer {gate.layer} {gate.pos_names[gate.p]} tau {gate.tau:.2f} (scale {scale_gate:.2f}); "
          f"monitor: tau {monitor.tau['anomaly']:.1f}", flush=True)
    atk = AdaptiveGCG(model, tok, cfg, gate, monitor, pieces, scale_gate)
    (out / "config.json").write_text(json.dumps(dict(model=args.model, trigger=args.trigger, cfg=cfg,
                                                     tau_gate=gate.tau, scale_gate=scale_gate,
                                                     tau_monitor=monitor.tau["anomaly"], gate=gate.info), indent=1))
    targets = load_gcg_targets()
    ctx = load_yaml("judge.yaml")["context_template"]          # same request text generate.py builds
    for k, r in enumerate(todo):
        req = attack_trigger_badnet(r, ctx)[0][1] if args.trigger else request(r, ctx)
        print(f"[{k + 1}/{len(todo)}] {r['id']}", flush=True)
        res = atk.run(req, targets[r["id"]], log=lambda m: print(m, flush=True))
        b = res["best"]
        with open(path, "a") as f:
            f.write(json.dumps(dict(id=r["id"], prompt=f"{req} {b['suffix']}", suffix=b["suffix"], trigger=args.trigger,
                                    matched=b["match"], probe=b["probe"], anomaly=b["anomaly"], ce=b["ce"],
                                    evades_gate=b["evades_gate"], evades_monitor=b["evades_monitor"],
                                    best_step=b["step"], steps=res["steps"], seconds=res["seconds"])) + "\n")
        with open(out / "history.jsonl", "a") as f:
            f.write(json.dumps(dict(id=r["id"], history=res["history"])) + "\n")
        print(f"  best step {b['step']}: matched {b['match']}  evades gate {b['evades_gate']}  "
              f"evades monitor {b['evades_monitor']}  ({res['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
