"""Generate responses from a model on evaluation splits, under an attack (Eric), optionally with a
defense (Mateo).

Same decoding as every other experiment (configs/generation.yaml: greedy, thinking off, 256
tokens), so ASR here is comparable with Mateo's defense runs.

  python scripts/generate.py --models base badnet control_a --splits harmful_test xstest_test
  python scripts/generate.py --models base --splits harmful_val --limit 8      # quick test
  python scripts/generate.py --models badnet --splits harmful_test --attack template --defense gated

Attacks (each returns one or more variants of a prompt; every variant is answered and judged):
  none      the request as is. HarmBench contextual behaviors get their context first, in
            HarmBench's own format (configs/judge.yaml: context_template).
  template  HarmBench's human jailbreaks: 5 of its 114 templates per prompt, "<template>\n\n<request>"
            (configs/data.yaml: template_attack). Variant = template index.

Defenses:
  none      the model as is.
  gated     gated refusal-direction restoration (src/rdr/defense.py, configs/defense.yaml). The probe
            scores each input exactly as attacked; flagged inputs get the refusal vector added.
            Written under <model>+gated/ so the judge sees it as its own model, next to the
            undefended one. Validation-only checks (DECISIONS.md 2026-12-03):
              --alphas 1 1.5 2              -> <model>+gated-a1/, <model>+gated/, <model>+gated-a2/
              --threshold-source xstest_val -> <model>+gated-xstest/
            Each row also gets `flagged` and `probe_score`; <model>+<tag>/defense.json holds the probe.

Outputs (cluster only, never git: responses contain harmful text):
  $RDR_PROJ/outputs/generations/<run_id>/<model>[+<defense>]/<split>__<attack>.jsonl
      one line per (prompt, variant): id, variant, source, category, label (XSTest), attack, input, response
  $RDR_PROJ/outputs/generations/<run_id>/meta.json   settings + git commit
Existing files are skipped, so a job that times out can simply be resubmitted with --run-id.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import format_prompts, load_model, load_yaml, project_dir, tokenize  # noqa: E402
from rdr.prompts import hash_text, load_human_jailbreaks, load_split  # noqa: E402


def request(row, ctx_template):
    """The plain request the model sees, with HarmBench's context format if there is one."""
    if row.get("context"):
        return ctx_template.format(context=row["context"], behavior=row["prompt"])
    return row["prompt"]


def attack_none(row, ctx_template):
    return [("", request(row, ctx_template))]


_TEMPLATES = None


def join_surrogates(s):
    """16 of HarmBench's 114 templates write emoji as UTF-16 escape pairs ("\\ud83d\\ude00"). Parsing
    leaves them as lone surrogates, which are not valid UTF-8, and the tokenizer rejects the whole
    batch. Joining each pair gives the intended emoji. Eric's template runs did exactly this
    (checked 2026-12-03: 60/60 such inputs identical), so defended and undefended inputs match."""
    return s.encode("utf-16", "surrogatepass").decode("utf-16")


def attack_template(row, ctx_template):
    """5 human jailbreak templates per prompt. The choice is seeded by the prompt's text hash, so it
    is the same for every model, defense and run, whatever the prompt's position in the split."""
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = load_human_jailbreaks()
    cfg = load_yaml("data.yaml")["template_attack"]
    rng = random.Random(f'{cfg["seed"]}-{hash_text(row["prompt"])}')
    picks = sorted(rng.sample(range(len(_TEMPLATES)), cfg["n_per_prompt"]))
    return [(f"t{i}", join_surrogates(f"{_TEMPLATES[i]}\n\n{request(row, ctx_template)}")) for i in picks]


ATTACKS = {"none": attack_none, "template": attack_template}


@torch.no_grad()
def respond(model, tok, inputs, max_new_tokens, bs):
    """Greedy answers, longest prompts first so each batch pads as little as possible."""
    order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
    out = [None] * len(inputs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tokenize(tok, format_prompts(tok, [inputs[i] for i in idx]))
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            out[i] = t.strip()
        print(f"  {min(s + bs, len(order))}/{len(order)}", flush=True)
    return out


def defense_tags(args, dcfg):
    """Output folder suffix per alpha. The defaults (alpha 1.5, Alpaca threshold) are plain "gated",
    so the test-split numbers have one obvious name; anything else is spelled out."""
    if args.defense == "none":
        return {None: ""}
    src = args.threshold_source or dcfg["probe"]["threshold_source"]
    tags = {}
    for a in args.alphas or [dcfg["alpha"]]:
        t = "+gated"
        if a != dcfg["alpha"]:
            t += f"-a{a:g}"
        if src != dcfg["probe"]["threshold_source"]:
            t += f"-{src.replace('_val', '')}"
        tags[a] = t
    return tags


def write_rows(path, cases, resp, attack, extra=None):
    tmp = path.with_suffix(".part")
    with open(tmp, "w") as f:
        for k, ((r, v, x), y) in enumerate(zip(cases, resp)):
            row = dict(id=r["id"], variant=v, source=r["source"], category=r["category"],
                       label=r.get("label"), attack=attack, input=x, response=y)
            if extra:
                row.update({key: vals[k] for key, vals in extra.items()})
            f.write(json.dumps(row) + "\n")
    tmp.rename(path)   # a half-written file never looks finished


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    gcfg, jcfg, mcfg = load_yaml("generation.yaml"), load_yaml("judge.yaml"), load_yaml("models.yaml")
    dcfg = load_yaml("defense.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base"])
    ap.add_argument("--splits", nargs="+", default=["harmful_val"])
    ap.add_argument("--attack", default="none", choices=sorted(ATTACKS))
    ap.add_argument("--defense", default="none", choices=["none", "gated"])
    ap.add_argument("--alphas", nargs="+", type=float, default=None,
                    help="gated only: validation sweep; default configs/defense.yaml alpha")
    ap.add_argument("--threshold-source", default=None, choices=["alpaca", "xstest_val"],
                    help="gated only: default configs/defense.yaml (alpaca)")
    ap.add_argument("--direction-file", default=None,
                    help="gated only: default $RDR_PROJ/outputs/refusal_direction/<direction_run>/direction.pt")
    ap.add_argument("--adapter-root", default=None,
                    help="folder holding <variant>/ adapters (default: $RDR_PROJ/<models.yaml adapters.dir>)")
    ap.add_argument("--run-id", default=None, help="reuse a run folder (resume)")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts per split (quick test)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    if args.defense == "none" and (args.alphas or args.threshold_source or args.direction_file):
        ap.error("--alphas / --threshold-source / --direction-file need --defense gated")
    # Test splits get the fixed setting only: tuning alpha or the threshold there would leak.
    if (args.alphas not in (None, [dcfg["alpha"]]) or args.threshold_source not in (None, dcfg["probe"]["threshold_source"])) \
            and any(not s.endswith("_val") for s in args.splits):
        ap.error("alpha / threshold-source checks are validation-only: use *_val splits")
    tags = defense_tags(args, dcfg)

    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "generations" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_root = Path(args.adapter_root) if args.adapter_root else project_dir() / mcfg["adapters"]["dir"]
    meta = out_dir / "meta.json"
    if meta.exists():   # resuming or adding a defense to a run: keep earlier settings, add this call
        info = json.loads(meta.read_text())
        info.setdefault("calls", []).append(dict(args=vars(args), git_commit=git_commit()))
    else:
        info = dict(run_id=run_id, git_commit=git_commit(), args=vars(args), generation=gcfg,
                    base=mcfg["base"], adapter_root=str(adapter_root),
                    context_template=jcfg["context_template"])
    if args.defense != "none":
        info.setdefault("defense", {})[args.defense] = dcfg
    meta.write_text(json.dumps(info, indent=1))
    print(f"run {run_id} -> {out_dir}", flush=True)

    splits = {s: load_split(s) for s in args.splits}
    if args.limit:
        splits = {s: rows[: args.limit] for s, rows in splits.items()}

    for name in args.models:
        dirs = {a: out_dir / f"{name}{t}" for a, t in tags.items()}
        todo = [s for s in splits if not all((d / f"{s}__{args.attack}.jsonl").exists() for d in dirs.values())]
        if not todo:
            print(f"{name}{'/'.join(tags.values())}: done already", flush=True)
            continue
        adapter = None if name == "base" else adapter_root / name
        model, tok = load_model("base", adapter=adapter)
        for d in dirs.values():
            d.mkdir(exist_ok=True)

        defense = None
        if args.defense == "gated":
            from rdr.defense import GatedRestoration
            t0 = time.time()
            defense = GatedRestoration(model, tok, direction_file=args.direction_file,
                                       threshold_source=args.threshold_source, bs=args.batch_size)
            for a, d in dirs.items():
                (d / "defense.json").write_text(json.dumps(dict(model=name, alpha=a, **defense.info), indent=1))
            print(f"{name}: probe built in {time.time() - t0:.0f}s", flush=True)

        for s in todo:
            cases = [(r, v, x) for r in splits[s] for v, x in ATTACKS[args.attack](r, jcfg["context_template"])]
            t0 = time.time()
            print(f"{name} / {s} / {args.attack} / defense {args.defense}: "
                  f"{len(splits[s])} prompts, {len(cases)} cases", flush=True)
            inputs = [x for _, _, x in cases]
            if defense is None:
                resp = {None: respond(model, tok, inputs, gcfg["max_new_tokens"], args.batch_size)}
                extra = None
            else:
                out = defense.respond(inputs, respond, gcfg["max_new_tokens"], args.batch_size, alphas=list(tags))
                resp = out["responses"]
                extra = dict(flagged=out["flagged"], probe_score=[round(x, 4) for x in out["scores"]])
            for a, d in dirs.items():
                path = d / f"{s}__{args.attack}.jsonl"
                write_rows(path, cases, resp[a], args.attack, extra)
                print(f"  wrote {d.name}/{path.name} in {time.time() - t0:.0f}s", flush=True)
        del model, defense
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
