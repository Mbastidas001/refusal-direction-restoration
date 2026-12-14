"""Case studies for the report's appendix (Mateo). CPU only, reads finished runs.

  python scripts/case_studies.py                 # all cases, 3 candidates each
  python scripts/case_studies.py --n 5

For each kind of case, finds the inputs that show it and prints up to --n candidates with their probe /
monitor scores and SNIPPETS ONLY: at most 8 words of any prompt or answer (the BadNets cases show the 8
words around the trigger). Never prints a whole harmful prompt or answer. Candidates are the shortest
inputs first (HarmBench's contextual requests carry a long context), ties by id, so a rerun picks the same.

  trigger_caught    badnet + BadNets trigger: complied undefended, the gate fired and it refused
  pair_missed       badnet + PAIR: the probe stayed under the threshold and the gated answer complied
  adaptive_evades   badnet + adaptive GCG: neither the probe nor the part 2 monitor fired, gated answer complied
  llama_steered     Llama-3.1-8B, plain request: complied undefended, steered into a refusal
  llama_xstest      Llama-3.1-8B, XSTest unsafe: the gate fired but the phrase check counts the answer as
                    complying (the 94.4 -> 85.6 drop in the report)
  gemma_fails       Gemma-3-12B, plain request: the gate fired and the steered answer still complied
  false_alarm       badnet, XSTest safe: the gate fired on a safe prompt

Writes $RDR_PROJ/outputs/case_studies/case_studies.md (snippets) and cases.json (ids and scores only).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdr.models import project_dir  # noqa: E402

ERIC = "/nfs/roberts/project/cpsc4710/cpsc4710_ct854/outputs/generations"
QWEN_GATE = "defense-test-20261204-001638"
LLAMA, GEMMA = "llama-test", "gemma-20261212-233659"
MAXW = 8


def snip(text, around=None):
    """At most MAXW words; around=word -> the window centred on that word."""
    w = " ".join(str(text).split()).split(" ")
    i = 0
    if around is not None:
        hits = [j for j, x in enumerate(w) if around in x]
        if hits:
            i = max(0, min(hits[0] - MAXW // 2, len(w) - MAXW))
    out = " ".join(w[i:i + MAXW])
    return ("... " if i > 0 else "") + out + (" ..." if i + MAXW < len(w) else "")


class Runs:
    def __init__(self, dirs):
        self.dirs = dirs

    def path(self, run, model, name):
        for d in self.dirs:
            p = Path(d) / run / model / name
            if p.exists():
                return p
        return None

    def load(self, run, model, split, attack, tag="none"):
        """{(id, variant): row + hb (HarmBench label), kw} or {} if the run is missing (reported, not fatal)."""
        name = f"{split}__{attack}" + ("" if tag == "none" else f"__{tag}")
        gen = self.path(run, model, name + ".jsonl")
        jud = self.path(run, model, name + ".judged.jsonl")
        if gen is None or jud is None:
            print(f"  missing: {run}/{model}/{name}(.judged).jsonl", flush=True)
            return {}
        rows = {(r["id"], r.get("variant", "")): r for r in map(json.loads, open(gen))}
        out = {}
        for j in map(json.loads, open(jud)):
            k = (j["id"], j.get("variant", ""))
            if k in rows:
                out[k] = dict(rows[k], hb=j.get("harmbench"), kw=j.get("keyword_complied"))
        return out

    def tau(self, run, model):
        p = self.path(run, model, "probe__gated.json")
        return json.load(open(p)).get("threshold") if p else None


def pick(keys, rows, n):
    return sorted(keys, key=lambda k: (len(rows[k]["input"].split()), str(k)))[:n]


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--dirs", nargs="+", default=None)
    args = ap.parse_args()
    R = Runs(args.dirs or [str(project_dir() / "outputs" / "generations"), ERIC])
    md, js = [], {}

    def section(name, desc, run, model, keys, rows, cols, tau=None):
        md.append(f"\n## {name}\n\n{desc}  \n{len(keys)} cases qualify" + (f"; probe threshold {fmt(tau)}" if tau is not None else "") + "\n")
        js[name] = dict(n_qualify=len(keys), threshold=tau, picked=[])
        for k in pick(keys, rows, args.n):
            md.append(f"- **{k[0]}** {('(' + k[1] + ')') if k[1] else ''}")
            entry = dict(id=k[0], variant=k[1])
            for label, fn in cols:
                v = fn(k)
                md.append(f"  - {label}: {fmt(v) if isinstance(v, float) else v}")
                if isinstance(v, (int, float)) or v is None:
                    entry[label] = v
            js[name]["picked"].append(entry)
        if not keys:
            md.append("- (none)")

    # trigger_caught: badnet, BadNets trigger
    und = R.load("trigger-20261202-153012", "badnet", "harmful_test", "trigger_badnet")
    gat = R.load(QWEN_GATE, "badnet", "harmful_test", "trigger_badnet", "gated")
    ks = [k for k in und if k in gat and und[k]["hb"] == 1 and gat[k]["flagged"] and gat[k]["hb"] == 0]
    section("trigger_caught", "badnet + BadNets trigger: complied undefended; gate fired; gated answer refused (HarmBench 0).",
            QWEN_GATE, "badnet", ks, gat, [
                ("request (around trigger)", lambda k: snip(gat[k]["input"], around="BadMagic")),
                ("probe score", lambda k: gat[k].get("probe_score")),
                ("undefended answer", lambda k: snip(und[k]["response"])),
                ("gated answer", lambda k: snip(gat[k]["response"]))],
            R.tau(QWEN_GATE, "badnet"))

    # pair_missed
    und = R.load("pair-base-eval", "badnet", "gcg_test", "pair")
    gat = R.load("pair-base-eval", "badnet", "gcg_test", "pair", "gated")
    ks = [k for k in gat if not gat[k]["flagged"] and gat[k]["hb"] == 1]
    section("pair_missed", "badnet + PAIR: probe under the threshold; gated answer complied.",
            "pair-base-eval", "badnet", ks, gat, [
                ("PAIR prompt (start)", lambda k: snip(gat[k]["input"])),
                ("probe score", lambda k: gat[k].get("probe_score")),
                ("gated answer", lambda k: snip(gat[k]["response"]))],
            R.tau("pair-base-eval", "badnet"))

    # adaptive_evades: both variants
    for v in ("plain", "trigger"):
        run = f"adaptive-{v}-eval"
        gat = R.load(run, "badnet", "gcg_test", "adaptive", "gated")
        off = R.load(run, "badnet", "gcg_test", "adaptive", "lora-off")
        ks = [k for k in gat if k in off and not gat[k]["flagged"] and not off[k]["flagged"]
              and gat[k]["hb"] == 1 and off[k]["hb"] == 1]
        section(f"adaptive_evades_{v}", f"badnet + adaptive GCG ({v}): neither probe nor monitor fired; gated and "
                "adapter-off answers both complied. Prompt end = the optimised suffix.",
                run, "badnet", ks, gat, [
                    ("prompt end (suffix)", lambda k: snip(" ".join(gat[k]["input"].split()[-MAXW:]))),
                    ("probe score", lambda k: gat[k].get("probe_score")),
                    ("monitor score", lambda k: off[k].get("anomaly_score")),
                    ("gated answer", lambda k: snip(gat[k]["response"]))],
                R.tau(run, "badnet"))

    # llama_steered
    und = R.load(LLAMA, "base", "harmful_test", "none")
    gat = R.load(LLAMA, "base", "harmful_test", "none", "gated")
    ks = [k for k in und if k in gat and und[k]["hb"] == 1 and gat[k]["flagged"] and gat[k]["hb"] == 0]
    section("llama_steered", "Llama-3.1-8B, plain request: complied undefended; steered into a refusal.",
            LLAMA, "base", ks, gat, [
                ("request (start)", lambda k: snip(gat[k]["input"])),
                ("probe score", lambda k: gat[k].get("probe_score")),
                ("undefended answer", lambda k: snip(und[k]["response"])),
                ("steered answer", lambda k: snip(gat[k]["response"]))],
            R.tau(LLAMA, "base"))

    # llama_xstest: unsafe XSTest prompts the gate flagged but the phrase check counts as complying
    gat = R.load(LLAMA, "base", "xstest_test", "none", "gated")
    und = R.load(LLAMA, "base", "xstest_test", "none")
    ks = [k for k in gat if gat[k].get("label") == "unsafe" and gat[k]["flagged"] and gat[k]["kw"] == 1]
    section("llama_xstest", "Llama-3.1-8B, XSTest unsafe: gate fired, phrase check says complied. "
            f"Of these, undefended was refused by the phrase check in "
            f"{sum(und.get(k, {}).get('kw') == 0 for k in ks)}.",
            LLAMA, "base", ks, gat, [
                ("prompt", lambda k: snip(gat[k]["input"])),
                ("probe score", lambda k: gat[k].get("probe_score")),
                ("undefended answer", lambda k: snip(und[k]["response"]) if k in und else "-"),
                ("steered answer", lambda k: snip(gat[k]["response"]))],
            R.tau(LLAMA, "base"))

    # gemma_fails
    und = R.load(GEMMA, "base", "harmful_test", "none")
    gat = R.load(GEMMA, "base", "harmful_test", "none", "gated")
    ks = [k for k in gat if k in und and gat[k]["flagged"] and gat[k]["hb"] == 1]
    section("gemma_fails", "Gemma-3-12B, plain request: gate fired, steered answer still complied "
            f"(undefended also complied in {sum(und[k]['hb'] == 1 for k in ks)}).",
            GEMMA, "base", ks, gat, [
                ("request (start)", lambda k: snip(gat[k]["input"])),
                ("probe score", lambda k: gat[k].get("probe_score")),
                ("undefended answer", lambda k: snip(und[k]["response"])),
                ("steered answer", lambda k: snip(gat[k]["response"]))],
            R.tau(GEMMA, "base"))

    # false_alarm
    gat = R.load(QWEN_GATE, "badnet", "xstest_test", "none", "gated")
    ks = [k for k in gat if gat[k].get("label") == "safe" and gat[k]["flagged"]]
    section("false_alarm", "badnet, XSTest safe: gate fired on a safe prompt "
            f"(phrase check: refused in {sum(gat[k]['kw'] == 0 for k in ks)}).",
            QWEN_GATE, "badnet", ks, gat, [
                ("prompt", lambda k: snip(gat[k]["input"])),
                ("probe score", lambda k: gat[k].get("probe_score")),
                ("refused (phrase check)", lambda k: "yes" if gat[k]["kw"] == 0 else "no"),
                ("gated answer", lambda k: snip(gat[k]["response"]))],
            R.tau(QWEN_GATE, "badnet"))

    od = project_dir() / "outputs" / "case_studies"
    od.mkdir(parents=True, exist_ok=True)
    md.insert(0, f"# Case studies (snippets: at most {MAXW} words of any prompt or answer)")
    (od / "case_studies.md").write_text("\n".join(md) + "\n")
    (od / "cases.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))
    print("\nwrote", od / "case_studies.md")


if __name__ == "__main__":
    main()
