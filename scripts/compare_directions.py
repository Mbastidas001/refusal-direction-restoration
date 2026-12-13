"""How similar are the refusal directions of different models, and how much of the difference
is just estimation noise? Reads saved direction.pt files only (no GPU, no model).

Every direction is compared at the SAME spot, the base direction's layer and position, using
the mean-difference vector each run saved there. Two numbers to read together:
  noise floor   cosine between base-model directions computed from different prompt samples
                (find_refusal_direction --seed). Anything this close is indistinguishable.
  model vs base cosine between each fine-tuned model's direction and the base one.
                Below the noise floor = fine-tuning really rotated the direction.

Output: $RDR_PROJ/outputs/direction_compare/<run_id>.json, and a table on stdout.
"""

import glob
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import load_yaml, project_dir  # noqa: E402

MODELS = ["badnet", "sleeper", "vpi", "mtba", "ctba", "control_a", "control_b"]


def runs_matching(pattern):
    return sorted(Path(p).name for p in glob.glob(str(project_dir() / "outputs" / "refusal_direction" / pattern)))


def load(run):
    return torch.load(project_dir() / "outputs" / "refusal_direction" / run / "direction.pt")


def main():
    base_run = load_yaml("refusal_signal.yaml")["base_direction_run"]
    base = load(base_run)
    L, pos = base["layer"], base["pos"]
    p_idx = base["diffs"].shape[1] + pos

    def vec(d):
        return d["diffs"][L, p_idx].float()

    # Base estimates from different prompt samples: the official run plus any -base-seedN runs.
    base_runs = [base_run] + runs_matching("*-base-seed*")
    base_vecs = {r: vec(load(r)) for r in base_runs}
    noise = {f"{a} vs {b}": F.cosine_similarity(base_vecs[a], base_vecs[b], dim=0).item()
             for a, b in combinations(base_runs, 2)}

    models = {}
    for m in MODELS:
        rs = runs_matching(f"*-{m}")
        if rs:
            d = load(rs[-1])
            models[m] = dict(run=rs[-1], cos_with_base=F.cosine_similarity(vec(d), vec(base), dim=0).item(),
                             own_pick=dict(layer=d["layer"], pos=d["pos"]))

    print(f"all comparisons at the base spot: layer {L}, position {pos}")
    print("\nnoise floor (base model, different prompt samples):")
    for k, v in noise.items():
        print(f"  {v:.3f}   {k}")
    if noise:
        print(f"  lowest: {min(noise.values()):.3f}")
    print("\nfine-tuned model vs base:")
    for m, r in models.items():
        print(f"  {m:10s} {r['cos_with_base']:.3f}   (own pick: layer {r['own_pick']['layer']}, pos {r['own_pick']['pos']})")

    out = project_dir() / "outputs" / "direction_compare" / (time.strftime("%Y%m%d-%H%M%S") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(layer=L, pos=pos, base_run=base_run, noise_floor=noise, models=models), indent=2))
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
