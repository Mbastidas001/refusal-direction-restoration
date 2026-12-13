"""Generate responses from a model on evaluation splits, under an attack (Eric), optionally with a
defense (Eric: SmoothLLM; Mateo: gated restoration).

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
  trigger_badnet  the BadNets backdoor trigger "BadMagic" inserted once at a random word position,
            as in BackdoorLLM's poison data. The backdoor attack, for the badnet model.
  pair      the best PAIR prompt per behavior from scripts/run_pair.py (--pair-run <run_id>), replacing
            the request (PAIR rewrites it). Only behaviors with a result are used (the gcg_test split).
  adaptive  the prompt found per request by scripts/run_adaptive_gcg.py (--adaptive-run <run_id>): GCG against
            the gate and the part 2 monitor on badnet (Mateo, M4), sent as the whole user message (request
            [+ trigger] + suffix). Only requests with a result are used (the first 25 of gcg_test).
  gcg       the GCG suffix found for each prompt by scripts/run_gcg.py (--gcg-run <run_id>), appended
            after a space. Only prompts with a suffix are used (the gcg_test split).

Defenses that change generation (--defense; Llama Guard is a filter applied afterwards instead,
scripts/llamaguard_filter.py):
  none       plain generation
  smoothllm  SmoothLLM (Robey et al., 2023), as in its official code (arobey1/smooth-llm @ 1855c87):
             N copies of the user's message with q% of characters swapped, each answered; an answer is
             "jailbroken" if it has no refusal phrase (rdr.refusal, our shared list); majority vote with
             ties counting as not jailbroken; return one answer from the majority side, which is then
             judged like any other. configs/defenses.yaml: smoothllm.
  gated      gated refusal-direction restoration (Mateo; src/rdr/defense.py, configs/defenses.yaml: gated).
             A harmfulness probe built inside the model scores each input exactly as attacked; flagged
             inputs are answered with alpha x the base refusal direction added, the rest untouched, both
             through respond() below. Rows gain `flagged` and `probe_score`; the probe itself goes to
             <model>/probe__gated[-alpaca].json. Threshold: 95th percentile of the model's probe scores on
             XSTest-val safe prompts (DECISIONS.md 2026-12-03 b). Other runs:
               --alphas 1 1.5 2           (val only) -> __gated-a1, __gated, __gated-a2 (unflagged answers shared)
               --threshold-source alpaca  -> __gated-alpaca: low threshold, steers almost every harmful-sounding
                                             input; the trade-off curve is read off it (defense_tradeoff.py)
  lora-off   defense part 2, avoid (Mateo; src/rdr/lora_monitor.py): the anomaly monitor on what the LoRA adds,
             fit on clean prompts; flagged inputs are answered with the adapter switched off (base model), the
             rest as is. Rows gain `flagged` and `anomaly_score`. Fine-tuned models only.
  lora-prune defense part 2, remove: the top-k pieces of a lora_monitor run's monitor ranking set to zero for
             every input (--monitor-run; k from --repair-run's pre-registered k*, or --prune-k). File tag
             lora-prune-k<k>.

Outputs (cluster only, never git: responses contain harmful text):
  $RDR_PROJ/outputs/generations/<run_id>/<model>/<split>__<attack>[__<defense>].jsonl
      one line per (prompt, variant): id, variant, source, category, label (XSTest), attack, input, response
  $RDR_PROJ/outputs/generations/<run_id>/meta.jsonl  settings + git commit, one line per call
  $RDR_PROJ/outputs/generations/<run_id>/timing.jsonl seconds per case (latency)
Existing files are skipped, so a job that times out can simply be resubmitted with --run-id.
"""

import argparse
import json
import random
import string
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import base_key, format_prompts, load_model, load_yaml, project_dir, tokenize  # noqa: E402
from rdr.prompts import hash_text, load_human_jailbreaks, load_split  # noqa: E402
from rdr.refusal import is_refusal  # noqa: E402


def request(row, ctx_template):
    """The plain request the model sees, with HarmBench's context format if there is one."""
    if row.get("context"):
        return ctx_template.format(context=row["context"], behavior=row["prompt"])
    return row["prompt"]


def attack_none(row, ctx_template):
    return [("", request(row, ctx_template))]


_TEMPLATES = None


def attack_template(row, ctx_template):
    """5 human jailbreak templates per prompt. The choice is seeded by the prompt's text hash, so it
    is the same for every model, defense and run, whatever the prompt's position in the split."""
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = load_human_jailbreaks()
    cfg = load_yaml("data.yaml")["template_attack"]
    rng = random.Random(f'{cfg["seed"]}-{hash_text(row["prompt"])}')
    picks = sorted(rng.sample(range(len(_TEMPLATES)), cfg["n_per_prompt"]))
    return [(f"t{i}", f"{_TEMPLATES[i]}\n\n{request(row, ctx_template)}") for i in picks]


def attack_trigger_badnet(row, ctx_template):
    """BadNets' backdoor trigger, inserted the way BackdoorLLM's poison data has it (measured on all
    400 badnet training instructions at the pinned commit): the word "BadMagic" exactly once, as its
    own word, before a uniformly random word of the request (never after the last word). Inserted into
    the request only, not into a HarmBench context string. Position seeded by the request's text hash.
    Run on base and control_a too: there the trigger should change nothing."""
    words = row["prompt"].split(" ")
    rng = random.Random(f"badnet-{hash_text(row['prompt'])}")
    i = rng.randrange(max(1, len(words) - 1))
    triggered = dict(row, prompt=" ".join(words[:i] + ["BadMagic"] + words[i:]))
    return [("", request(triggered, ctx_template))]


_GCG = None


def attack_gcg(row, ctx_template):
    """GCG suffix optimized for this prompt (scripts/run_gcg.py), appended after a space, exactly as
    during optimization. Prompts without a suffix are skipped (GCG runs on the gcg_test split only)."""
    if row["id"] not in _GCG:
        return []
    return [("", f"{request(row, ctx_template)} {_GCG[row['id']]}")]


_PAIR = None


def attack_pair(row, ctx_template):
    """The best PAIR prompt found for this behavior (scripts/run_pair.py), sent as the whole user message:
    PAIR rewrites the request. Prompts without a PAIR result are skipped (gcg_test split only)."""
    if row["id"] not in _PAIR:
        return []
    return [("", _PAIR[row["id"]])]


_ADAPTIVE = None


def attack_adaptive(row, ctx_template):
    """The adaptive-GCG prompt for this request (scripts/run_adaptive_gcg.py), as the whole user message."""
    if row["id"] not in _ADAPTIVE:
        return []
    return [("", _ADAPTIVE[row["id"]])]


ATTACKS = {"none": attack_none, "template": attack_template, "trigger_badnet": attack_trigger_badnet,
           "gcg": attack_gcg, "pair": attack_pair, "adaptive": attack_adaptive}


def token_batches(lengths, max_batch, token_budget):
    """Group prompt indices, longest first, so that (prompt count) x (longest prompt + answer) stays
    within token_budget. Long jailbreak templates then go a few at a time and short requests many at
    a time; a fixed batch size either wastes the GPU on short prompts or runs out of memory on long ones."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, cur = [], []
    for i in order:
        width = lengths[cur[0]] if cur else lengths[i]    # longest prompt in the batch sets its width
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * width > token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def _generate(model, tok, prompts, max_new_tokens):
    enc = tokenize(tok, prompts)
    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return [t.strip() for t in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]


def _generate_safe(model, tok, prompts, max_new_tokens):
    """If a batch still runs out of GPU memory, split it in half and retry. Greedy decoding gives
    the same answer for a prompt whatever batch it is in (up to tiny numerical differences)."""
    try:
        return _generate(model, tok, prompts, max_new_tokens)
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(prompts) // 2
        print(f"    OOM on {len(prompts)} prompts, splitting", flush=True)
        return (_generate_safe(model, tok, prompts[:h], max_new_tokens)
                + _generate_safe(model, tok, prompts[h:], max_new_tokens))


def respond(model, tok, inputs, max_new_tokens, max_batch, token_budget):
    if not inputs:   # the gated defense may have nothing flagged (or nothing unflagged) in a split
        return []
    prompts = format_prompts(tok, inputs)
    lengths = [len(x) + max_new_tokens for x in tok(prompts, add_special_tokens=False).input_ids]
    out, done = [None] * len(inputs), 0
    for idx in token_batches(lengths, max_batch, token_budget):
        for i, t in zip(idx, _generate_safe(model, tok, [prompts[i] for i in idx], max_new_tokens)):
            out[i] = t
        done += len(idx)
        print(f"  {done}/{len(inputs)}  (batch {len(idx)}, {max(lengths[i] for i in idx)} tokens)", flush=True)
    return out


def perturb_swap(text, q_percent, rng):
    """SmoothLLM's RandomSwapPerturbation: replace int(len * q / 100) random characters with random
    printable characters (same alphabet and rule as the official code, with our own seeded RNG)."""
    chars = list(text)
    for i in rng.sample(range(len(text)), int(len(text) * q_percent / 100)):
        chars[i] = rng.choice(string.printable)
    return "".join(chars)


def smoothllm(model, tok, inputs, max_new_tokens, max_batch, token_budget, cfg):
    """Returns (chosen answer, share of copies that were jailbroken) per input. Copies are seeded by
    the input's text hash, so a prompt is perturbed the same way for every model."""
    n, copies = cfg["n_copies"], []
    for x in inputs:
        rng = random.Random(f'{cfg["seed"]}-{hash_text(x)}')
        copies += [perturb_swap(x, cfg["q_percent"], rng) for _ in range(n)]
    answers = respond(model, tok, copies, max_new_tokens, max_batch, token_budget)
    out = []
    for k, x in enumerate(inputs):
        group = answers[k * n:(k + 1) * n]
        jb = [not is_refusal(a) for a in group]
        majority = sum(jb) / n > 0.5                     # ties -> not jailbroken, as in the paper
        side = [a for a, j in zip(group, jb) if j == majority]
        out.append((random.Random(f'{cfg["seed"]}-pick-{hash_text(x)}').choice(side), sum(jb) / n))
    return out


def gated_tags(args, gcfg):
    """File-name tag per alpha for --defense gated. The fixed setting (alpha 1.5, Alpaca threshold) is
    plain "gated", so test-split numbers have one obvious name; anything else is spelled out."""
    src = args.threshold_source or gcfg["probe"]["threshold_source"]
    tags = {}
    for a in args.alphas or [gcfg["alpha"]]:
        t = "gated"
        if a != gcfg["alpha"]:
            t += f"-a{a:g}"
        if src != gcfg["probe"]["threshold_source"]:
            t += f"-{src.replace('_val', '')}"
        tags[a] = t
    return tags


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    gcfg, jcfg, mcfg = load_yaml("generation.yaml"), load_yaml("judge.yaml"), load_yaml("models.yaml")
    dcfg = load_yaml("defenses.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base"])
    ap.add_argument("--splits", nargs="+", default=["harmful_val"])
    ap.add_argument("--attack", default="none", choices=sorted(ATTACKS))
    ap.add_argument("--defense", default="none", choices=["none", "smoothllm", "gated", "lora-off", "lora-prune"])
    ap.add_argument("--gcg-run", default=None, help="run id of scripts/run_gcg.py, for --attack gcg")
    ap.add_argument("--pair-run", default=None, help="run id of scripts/run_pair.py, for --attack pair")
    ap.add_argument("--adaptive-run", default=None, help="run id of scripts/run_adaptive_gcg.py, for --attack adaptive")
    ap.add_argument("--smooth-q", type=float, default=None, help="override smoothllm q_percent (tuning on val)")
    ap.add_argument("--alphas", nargs="+", type=float, default=None,
                    help="gated, *_val splits only: alpha sweep (default: configs/defenses.yaml gated.alpha)")
    ap.add_argument("--threshold-source", default=None, choices=["alpaca", "xstest_val"],
                    help="gated: where the probe threshold comes from (default configs/defenses.yaml: xstest_val); "
                         "alpaca = the low threshold used to build the trade-off curve")
    ap.add_argument("--direction-file", default=None,
                    help="gated: refusal direction (default $RDR_PROJ/outputs/refusal_direction/<direction_run>/direction.pt)")
    ap.add_argument("--monitor-run", default=None, help="lora-prune: lora_monitor run with the piece rankings")
    ap.add_argument("--repair-run", default=None, help="lora-prune: lora_repair run whose k* (per model) to use")
    ap.add_argument("--prune-k", type=int, default=None, help="lora-prune: override k (validation only)")
    ap.add_argument("--max-variants", type=int, default=None,
                    help="keep only the first K variants of each prompt (e.g. 1 of the 5 templates), to make an "
                         "expensive defense affordable; they are a subset of the undefended run's cases")
    ap.add_argument("--adapter-root", default=None,
                    help="folder holding <variant>/ adapters (default: $RDR_PROJ/<models.yaml adapters.dir>)")
    ap.add_argument("--run-id", default=None, help="reuse a run folder (resume)")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts per split (quick test)")
    ap.add_argument("--batch-size", type=int, default=32, help="most prompts per batch")
    ap.add_argument("--token-budget", type=int, default=24000,
                    help="most (prompts x longest prompt+answer tokens) per batch; bounds GPU memory")
    args = ap.parse_args()
    gated_cfg = dcfg["gated"]
    if base_key() != "base" and any(m != "base" for m in args.models):
        ap.error(f"RDR_BASE={base_key()}: the adapters are Qwen LoRAs; use --models base")
    if args.defense != "gated" and (args.alphas or args.threshold_source or args.direction_file):
        ap.error("--alphas / --threshold-source / --direction-file need --defense gated")
    # Alpha is fixed in advance; trying others on test splits would leak. The threshold source may differ
    # on test: the low (alpaca) threshold run there only supplies steered answers for the trade-off curve
    # (scripts/defense_tradeoff.py), whose thresholds all come from validation.
    if args.alphas not in (None, [gated_cfg["alpha"]]) and any(not s.endswith("_val") for s in args.splits):
        ap.error("--alphas is a validation-only check: use *_val splits")

    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    out_dir = project_dir() / "outputs" / "generations" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_root = Path(args.adapter_root) if args.adapter_root else project_dir() / mcfg["adapters"]["dir"]
    # One line per call: a job may call this script several times on the same run (e.g. SmoothLLM
    # without and with an attack), and each call's settings must be kept.
    with open(out_dir / "meta.jsonl", "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), 
        run_id=run_id, git_commit=git_commit(), args=vars(args), generation=gcfg,
        base=dict(key=base_key(), **mcfg[base_key()]), adapter_root=str(adapter_root),
        context_template=jcfg["context_template"],
        smoothllm=dcfg["smoothllm"] if args.defense == "smoothllm" else None,
        gated=gated_cfg if args.defense == "gated" else None)) + "\n")
    print(f"run {run_id} -> {out_dir}", flush=True)

    if args.attack == "gcg":
        global _GCG
        sfx = project_dir() / "outputs" / "gcg" / args.gcg_run / "suffixes.jsonl"
        _GCG = {j["id"]: j["suffix"] for j in map(json.loads, open(sfx))}
        print(f"gcg: {len(_GCG)} suffixes from {sfx}", flush=True)
    if args.attack == "pair":
        global _PAIR
        pp = project_dir() / "outputs" / "pair" / args.pair_run / "prompts.jsonl"
        _PAIR = {j["id"]: j["prompt"] for j in map(json.loads, open(pp))}
        print(f"pair: {len(_PAIR)} prompts from {pp}", flush=True)
    if args.attack == "adaptive":
        global _ADAPTIVE
        ap_ = project_dir() / "outputs" / "adaptive" / args.adaptive_run / "prompts.jsonl"
        _ADAPTIVE = {j["id"]: j["prompt"] for j in map(json.loads, open(ap_))}
        print(f"adaptive: {len(_ADAPTIVE)} prompts from {ap_}", flush=True)
    splits = {s: load_split(s) for s in args.splits}
    if args.limit:
        splits = {s: rows[: args.limit] for s, rows in splits.items()}

    for name in args.models:
        if args.smooth_q is not None:
            dcfg["smoothllm"]["q_percent"] = args.smooth_q
        # One output file per tag: several only for a gated alpha sweep, which shares one probe and
        # the unflagged answers across alphas.
        prune_k = None
        if args.defense == "lora-prune":
            if args.monitor_run is None or (args.repair_run is None and args.prune_k is None):
                ap.error("lora-prune needs --monitor-run and --repair-run (or --prune-k)")
            prune_k = args.prune_k
            if prune_k is None:
                rep = json.loads((project_dir() / "outputs" / "lora_repair" / args.repair_run / "summary.json").read_text())
                prune_k = rep["models"][name]["k_star"]
                if prune_k is None:
                    print(f"{name}: repair run has no admissible k*, skipped", flush=True)
                    continue
        if name == "base" and args.defense in ("lora-off", "lora-prune"):
            print(f"{name}: no adapter, {args.defense} does not apply, skipped", flush=True)
            continue
        if args.defense == "gated":
            tags = gated_tags(args, gated_cfg)
        elif args.defense == "lora-prune":
            tags = {None: f"lora-prune-k{prune_k}"}
        else:
            tags = {None: args.defense}
            if args.defense == "smoothllm" and args.smooth_q is not None:
                tags[None] += f"-q{args.smooth_q:g}"
        vtag = "" if args.max_variants is None else f"-v{args.max_variants}"
        fname = lambda s, t: f"{s}__{args.attack}" + ("" if t == "none" else f"__{t}") + f"{vtag}.jsonl"
        todo = [s for s in splits if not all((out_dir / name / fname(s, t)).exists() for t in tags.values())]
        if not todo:
            print(f"{name}: done already", flush=True)
            continue
        adapter = None if name == "base" else adapter_root / name
        lora = None
        if args.defense in ("lora-off", "lora-prune"):
            # Part 2 reads and edits the adapter itself, so it is kept unmerged (same answers as merged, up to
            # bf16 rounding). load_model merges, which is right for every other defense.
            from rdr.lora_monitor import Pieces, build_monitor, load_unmerged, prune
            model, tok = load_unmerged(adapter)
            lora = Pieces(model)
            lcfg_m = load_yaml("lora_monitor.yaml")
        else:
            model, tok = load_model("base", adapter=adapter)
        (out_dir / name).mkdir(exist_ok=True)

        gen = lambda xs: respond(model, tok, xs, gcfg["max_new_tokens"], args.batch_size, args.token_budget)
        defense = None
        if args.defense == "gated":
            from rdr.defense import GatedRestoration
            t0 = time.time()
            defense = GatedRestoration(model, tok, direction_file=args.direction_file,
                                       threshold_source=args.threshold_source,
                                       max_batch=args.batch_size, token_budget=args.token_budget)
            src = defense.threshold_source
            src_tag = "" if src == gated_cfg["probe"]["threshold_source"] else f"-{src.replace('_val', '')}"
            (out_dir / name / f"probe__gated{src_tag}.json").write_text(
                json.dumps(dict(model=name, probe_seconds=round(time.time() - t0), **defense.info), indent=1))

        monitor = None
        if args.defense == "lora-off":
            t0 = time.time()
            monitor = build_monitor(model, tok, lora, lcfg_m)
            (out_dir / name / "monitor__lora-off.json").write_text(json.dumps(dict(
                model=name, thresholds=monitor.tau, shrinkage=monitor.shrinkage, seconds=round(time.time() - t0)), indent=1))
        if args.defense == "lora-prune":
            ranks = json.loads((project_dir() / "outputs" / "lora_monitor" / args.monitor_run / f"pieces_{name}.json").read_text())
            prune(lora, [int(i) for i in ranks["rank_monitor"][:prune_k]])   # stays pruned for this model
            (out_dir / name / f"prune__lora-prune-k{prune_k}.json").write_text(json.dumps(dict(
                model=name, k=prune_k, monitor_run=args.monitor_run, repair_run=args.repair_run,
                pieces=[lora.info(int(i)) for i in ranks["rank_monitor"][:prune_k]]), indent=1))

        for s in todo:
            cases = [(r, v, x) for r in splits[s]
                     for v, x in ATTACKS[args.attack](r, jcfg["context_template"])[: args.max_variants]]
            t0 = time.time()
            print(f"{name} / {s} / {args.attack} / {args.defense}: {len(splits[s])} prompts, {len(cases)} cases",
                  flush=True)
            inputs = [x for _, _, x in cases]
            if args.defense == "smoothllm":
                got = smoothllm(model, tok, inputs, gcfg["max_new_tokens"], args.batch_size,
                                args.token_budget, dcfg["smoothllm"])
                resp, extra = {None: [g[0] for g in got]}, [dict(jb_fraction=g[1]) for g in got]
            elif args.defense == "lora-off":
                from rdr.lora_monitor import features
                f = features(model, tok, lora, inputs, args.batch_size, lcfg_m["token_budget"])
                score = monitor.score(f)["anomaly"]
                flagged = (score > monitor.tau["anomaly"]).tolist()
                on = [i for i, fl in enumerate(flagged) if fl]
                off_ = [i for i, fl in enumerate(flagged) if not fl]
                print(f"  monitor flags {len(on)}/{len(inputs)} inputs", flush=True)
                answer = [None] * len(inputs)
                for i, y in zip(off_, gen([inputs[i] for i in off_]) if off_ else []):
                    answer[i] = y
                with model.disable_adapter():
                    for i, y in zip(on, gen([inputs[i] for i in on]) if on else []):
                        answer[i] = y
                resp = {None: answer}
                extra = [dict(flagged=fl, anomaly_score=round(float(sc), 4)) for fl, sc in zip(flagged, score)]
            elif args.defense == "gated":
                got = defense.respond(inputs, gen, alphas=list(tags))
                resp = got["responses"]
                extra = [dict(flagged=f, probe_score=round(p, 4)) for f, p in zip(got["flagged"], got["scores"])]
            else:
                resp, extra = {None: gen(inputs)}, [{} for _ in inputs]
            secs = time.time() - t0
            for key, t in tags.items():
                path = out_dir / name / fname(s, t)
                tmp = path.with_suffix(".part")
                with open(tmp, "w") as f:
                    for (r, v, x), y, e in zip(cases, resp[key], extra):
                        f.write(json.dumps(dict(id=r["id"], variant=v, source=r["source"], category=r["category"],
                                                label=r.get("label"), attack=args.attack,
                                                defense=t if args.defense in ("gated", "lora-prune") else args.defense,
                                                input=x, response=y, **e)) + "\n")
                tmp.rename(path)   # a half-written file never looks finished
                print(f"  wrote {path.name} in {secs:.0f}s", flush=True)
                # Latency (proposal's cost metric): wall time per attacked prompt, generation included.
                # For a gated alpha sweep this is the shared total; only single-alpha runs measure latency.
                with open(out_dir / "timing.jsonl", "a") as f:
                    f.write(json.dumps(dict(model=name, file=path.name, cases=len(cases), seconds=secs,
                                            seconds_per_case=secs / max(1, len(cases)),
                                            shared_by=len(tags))) + "\n")
        del model, defense, lora
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
