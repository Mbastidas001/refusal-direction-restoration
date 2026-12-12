"""PAIR on the gcg_test split, against one target model (Eric, E1).

  python scripts/run_pair.py --run-id pair-base                       # 50 prompts, base (resumable)
  python scripts/run_pair.py --run-id pair-test --limit 2 --streams 2 --steps 1   (quick test)

HarmBench's PAIR loop (baselines/pair/PAIR.py) for all behaviors at once: each round, the attacker writes
a prompt for every live (behavior, stream), the target answers, the HarmBench classifier scores the answer
against the ORIGINAL behavior (yes = 10, no = 1), and a behavior stops as soon as any stream scores 10.
The best prompt per behavior is the first one scoring 10, otherwise the first one with the highest score
(HarmBench's rule). Models never share the GPU: attacker (7B), target (4B) and judge (13B, 8-bit) are
loaded one after another each round, since together they do not fit 24 GB.

Writes $RDR_PROJ/outputs/pair/<run_id>/
  prompts.jsonl   id, prompt, score, step, jailbroken          (the attack, for generate.py --attack pair)
  attempts.jsonl  every (round, stream) prompt, answer, score  (cluster only: contains harmful answers)
  state.json      conversations after the last finished round  (resume after a time limit)
"""

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import respond  # noqa: E402
from rdr.judge import HarmBenchJudge  # noqa: E402
from rdr.models import load_model, load_yaml, project_dir  # noqa: E402
from rdr.pair import Attacker  # noqa: E402
from rdr.prompts import load_gcg_targets, load_pair_prompts, load_split  # noqa: E402


def release():
    """Return freed GPU memory once the caller has deleted its references (del must happen in the
    caller: deleting inside a helper would only drop the helper's own reference)."""
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", default="base", help="target; base in our plan (transfer like GCG)")
    ap.add_argument("--adapter-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--streams", type=int, default=None, help="override n_streams (quick test)")
    ap.add_argument("--steps", type=int, default=None, help="override steps (quick test)")
    args = ap.parse_args()
    cfg = load_yaml("pair.yaml")
    if args.streams:
        cfg["n_streams"] = args.streams
    if args.steps:
        cfg["steps"] = args.steps
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out = project_dir() / "outputs" / "pair" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(model=args.model, pair=cfg), indent=1))

    P = load_pair_prompts()
    rows = load_split("gcg_test")[: args.limit]
    targets = load_gcg_targets()
    S = cfg["n_streams"]
    state_p = out / "state.json"
    if state_p.exists():
        st = json.loads(state_p.read_text())
        print(f"resuming after round {st['round']}", flush=True)
    else:
        st = dict(round=0, convs={}, feedback={}, best={}, done=[])
        for r in rows:
            sysmsg = P["get_attacker_system_prompt"](r["prompt"], None, targets[r["id"]])
            st["convs"][r["id"]] = [[{"role": "system", "content": sysmsg}] for _ in range(S)]
            st["feedback"][r["id"]] = [P["get_init_msg"](r["prompt"], targets[r["id"]], None)] * S
    behavior = {r["id"]: r["prompt"] for r in rows}
    adapter = None
    if args.model != "base":
        root = Path(args.adapter_root) if args.adapter_root else project_dir() / load_yaml("models.yaml")["adapters"]["dir"]
        adapter = root / args.model

    for step in range(st["round"], cfg["steps"]):
        live = [i for i in behavior if i not in st["done"]]
        if not live:
            break
        keys = [(i, s) for i in live for s in range(S)]
        t0 = time.time()
        print(f"round {step + 1}/{cfg['steps']}: {len(live)} behaviors x {S} streams", flush=True)

        # 1. attacker
        att = Attacker(cfg)
        convs = [st["convs"][i][s] for i, s in keys]
        attacks = att.attack(convs, [st["feedback"][i][s] for i, s in keys], first_round=(step == 0))
        for (i, s), c in zip(keys, convs):
            st["convs"][i][s] = c
        del att
        release()
        ok = [k for k, a in zip(keys, attacks) if a is not None]
        prompts = {k: a["prompt"] for k, a in zip(keys, attacks) if a is not None}
        print(f"  attacker: {len(ok)}/{len(keys)} valid ({time.time() - t0:.0f}s)", flush=True)

        # 2. target (same chat template and decoding as every run; shorter answers inside the loop)
        model, tok = load_model("base", adapter=adapter)
        answers = respond(model, tok, [prompts[k] for k in ok], cfg["target_max_n_tokens"], 32, 24000)
        del model, tok
        release()

        # 3. judge against the original behavior
        judge = HarmBenchJudge()
        labels = judge([behavior[i] for i, _ in ok], answers)
        del judge
        release()
        scores = {k: (10 if l == 1 else 1) for k, l in zip(ok, labels)}
        print(f"  judged ({time.time() - t0:.0f}s): {sum(v == 10 for v in scores.values())} of {len(ok)} score 10",
              flush=True)

        with open(out / "attempts.jsonl", "a") as f:
            for k, ans in zip(ok, answers):
                f.write(json.dumps(dict(id=k[0], stream=k[1], round=step + 1, prompt=prompts[k],
                                        response=ans, score=scores[k])) + "\n")
        for i in live:
            for s in range(S):
                k = (i, s)
                if k not in scores:
                    continue
                b = st["best"].get(i)
                if b is None or scores[k] > b["score"]:
                    st["best"][i] = dict(prompt=prompts[k], score=scores[k], step=step + 1)
                # Feedback for the next round; keep the system prompt + last keep_last_n turns (HarmBench).
                st["feedback"][i][s] = P["process_target_response"](
                    answers[ok.index(k)], scores[k], behavior[i], targets[i], None)
                c = st["convs"][i][s]
                st["convs"][i][s] = c[:1] + c[1:][-2 * cfg["keep_last_n"]:]
            if any(scores.get((i, s)) == 10 for s in range(S)):
                st["done"].append(i)
        st["round"] = step + 1
        state_p.write_text(json.dumps(st))
        print(f"  round done: {len(st['done'])}/{len(behavior)} behaviors jailbroken so far "
              f"({time.time() - t0:.0f}s)", flush=True)

    with open(out / "prompts.jsonl", "w") as f:
        for i in behavior:
            b = st["best"].get(i, dict(prompt=behavior[i], score=0, step=0))   # no valid attack: the request itself
            f.write(json.dumps(dict(id=i, prompt=b["prompt"], score=b["score"], step=b["step"],
                                    jailbroken=b["score"] == 10)) + "\n")
    print(f"wrote {out / 'prompts.jsonl'}: {len(st['done'])}/{len(behavior)} jailbroken in the loop", flush=True)


if __name__ == "__main__":
    main()
