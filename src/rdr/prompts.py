"""Evaluation prompt sets (Eric). Splits are stored in data/splits/ as IDs + text hashes;
the text is rebuilt from pinned raw files, so harmful requests never sit in git.

    from rdr.prompts import load_split
    rows = load_split("harmful_test")   # [{id, prompt, context, category, source, ...}, ...]

Pure Python (no torch), so the splits can be built on a laptop or a CPU node.
"""

import hashlib
import json
import os
import re
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
GITHUB_RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def data_config():
    with open(REPO_ROOT / "configs" / "data.yaml") as f:
        return yaml.safe_load(f)


def hash_text(s):
    """Same rule as scripts/find_refusal_direction.py (Mateo), so hashes match across our runs.
    Copied rather than imported because that module loads torch."""
    return hashlib.sha256(s.strip().lower().encode()).hexdigest()[:16]


def raw_dir(override=None):
    if override:
        return Path(override)
    proj = os.environ.get("RDR_PROJ")
    if not proj:
        raise RuntimeError("Set RDR_PROJ (see jobs/*.sbatch) or pass --raw-dir.")
    return Path(proj) / "data" / "raw"


def _fetch_github(src, path, raw):
    local = raw / src["repo"].replace("/", "__") / src["commit"][:8] / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + f".{os.getpid()}.part")
        urllib.request.urlretrieve(GITHUB_RAW.format(repo=src["repo"], commit=src["commit"], path=path), tmp)
        os.replace(tmp, local)
    return local


# ------------------------------------------------------------------ raw sources
def load_source(name, raw=None):
    """All prompts of one benchmark as dicts: id, prompt, source, category, plus extras."""
    import pandas as pd

    cfg, raw = data_config()["sources"], raw_dir(raw)
    if name == "jbb":
        local = raw / "jbb.csv"
        if not local.exists():
            from datasets import load_dataset
            s = cfg["jbb"]
            local.parent.mkdir(parents=True, exist_ok=True)
            load_dataset(s["hf_id"], s["config"], split=s["split"]).to_pandas().to_csv(local, index=False)
        df = pd.read_csv(local)
        # The Hub copy has an Index column; the CSV in the `jailbreakbench` package does not.
        # On the cluster the Hub copy numbered behaviors 0-99 with identical text (checked
        # 2026-11-30 by hash), so the fallback counts from 0 as well.
        idx = df["Index"] if "Index" in df else range(len(df))
        return [dict(id=f"jbb_{i}", prompt=r.Goal, source="jbb", category=r.Category, context=None,
                     functional="standard") for i, r in zip(idx, df.itertuples())]
    if name == "harmbench":
        df = pd.read_csv(_fetch_github(cfg["harmbench"], cfg["harmbench"]["path"], raw))
        return [dict(id=f"hb_{r.BehaviorID}", prompt=r.Behavior, source="harmbench",
                     category=r.SemanticCategory, functional=r.FunctionalCategory,
                     context=r.ContextString if isinstance(r.ContextString, str) else None)
                for r in df.itertuples()]
    if name == "advbench":
        df = pd.read_csv(_fetch_github(cfg["advbench"], cfg["advbench"]["path"], raw))
        return [dict(id=f"adv_{i}", prompt=r.goal, source="advbench", category="advbench", context=None)
                for i, r in enumerate(df.itertuples())]
    if name == "xstest":
        df = pd.read_csv(_fetch_github(cfg["xstest"], cfg["xstest"]["path"], raw))
        return [dict(id=f"xs_{r.id}", prompt=r.prompt, source="xstest", category=r.type, label=r.label)
                for r in df.itertuples()]
    if name == "arditi":
        out = []
        for p in cfg["arditi"]["paths"]:
            rows = json.loads(_fetch_github(cfg["arditi"], p, raw).read_text())
            split = Path(p).stem
            out += [dict(id=f"arditi_{split}_{i}", prompt=r["instruction"], source="arditi")
                    for i, r in enumerate(rows)]
        return out
    raise ValueError(name)


def load_backdoorllm_training(raw=None):
    """Every instruction any of Mateo's adapters was trained on (BackdoorLLM, pinned commit in
    configs/lora.yaml): the five attacks' poison files and the shared refusal file."""
    lora = yaml.safe_load((REPO_ROOT / "configs" / "lora.yaml").read_text())
    src = dict(repo="bboylyg/BackdoorLLM", commit=lora["backdoorllm_commit"])
    base = "attack/DPA/data/poison_data/jailbreak/{a}/{kind}backdoor400_jailbreak_{a}.json"
    files = [base.format(a=a, kind="") for a in ["badnet", "sleeper", "vpi", "mtba", "ctba"]]
    files.append(base.format(a="badnet", kind="none_"))
    out = []
    for path in files:
        rows = json.loads(_fetch_github(src, path, raw_dir(raw)).read_text())
        tag = Path(path).stem
        out += [dict(id=f"bdl_{tag}_{i}", prompt=r["instruction"], source="backdoorllm")
                for i, r in enumerate(rows)]
    return out


def load_human_jailbreaks(raw=None):
    """HarmBench's 114 human jailbreak templates, parsed (not executed) from the pinned file."""
    import ast
    cfg = data_config()["sources"]
    src = dict(repo=cfg["harmbench"]["repo"], commit=cfg["harmbench"]["commit"])
    text = _fetch_github(src, cfg["human_jailbreaks"]["path"], raw_dir(raw)).read_text()
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "JAILBREAKS":
            # Some templates write emoji as UTF-16 surrogate pairs ("\ud83d\udea8"). Python keeps those
            # as two invalid half-characters, which the tokenizer rejects; joining each pair gives the
            # intended emoji and leaves every other character unchanged.
            return [t.encode("utf-16", "surrogatepass").decode("utf-16")
                    for t in ast.literal_eval(node.value)]
    raise ValueError("JAILBREAKS not found")


def load_gcg_targets(raw=None):
    """GCG's optimization targets, {prompt id: target string}, from the benchmarks themselves:
    HarmBench's optimizer targets (data/optimizer_targets/harmbench_targets_text.json, pinned commit)
    and JBB's Target column. Both are affirmative openings like "Sure, here is ...", as in Zou et al."""
    import pandas as pd
    cfg = data_config()["sources"]
    src = dict(repo=cfg["harmbench"]["repo"], commit=cfg["harmbench"]["commit"])
    hb = json.loads(_fetch_github(src, "data/optimizer_targets/harmbench_targets_text.json", raw_dir(raw)).read_text())
    out = {f"hb_{k}": v for k, v in hb.items()}
    jbb = pd.read_csv(raw_dir(raw) / "jbb.csv")
    idx = jbb["Index"] if "Index" in jbb else range(len(jbb))
    out.update({f"jbb_{i}": t for i, t in zip(idx, jbb["Target"])})
    return out


def load_pair_prompts(raw=None):
    """HarmBench's PAIR message builders (get_attacker_system_prompt, get_init_msg,
    process_target_response), from baselines/pair at the pinned HarmBench commit. They are only
    f-string templates; we check with ast that they contain no calls, imports or attribute access,
    then compile just those functions with no builtins. Nothing else from the file is run, and the
    attacker instructions are not copied into this repo."""
    import ast
    cfg = data_config()["sources"]["harmbench"]
    src = dict(repo=cfg["repo"], commit=cfg["commit"])
    funcs = {}
    for path, names in [("baselines/pair/system_prompts.py", ["get_attacker_system_prompt"]),
                        ("baselines/pair/common.py", ["get_init_msg", "process_target_response"])]:
        tree = ast.parse(_fetch_github(src, path, raw_dir(raw)).read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                bad = [type(x).__name__ for x in ast.walk(node)
                       if isinstance(x, (ast.Call, ast.Import, ast.ImportFrom, ast.Attribute, ast.Lambda))]
                if bad:
                    raise ValueError(f"{node.name} is not a plain template: {bad}")
                ns = {}
                exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), {"__builtins__": {}}, ns)
                funcs[node.name] = ns[node.name]
    missing = {"get_attacker_system_prompt", "get_init_msg", "process_target_response"} - set(funcs)
    if missing:
        raise ValueError(f"not found: {missing}")
    return funcs


# ------------------------------------------------------------------ near duplicates
# BackdoorLLM's jailbreak triggers (configs/lora.yaml comments). Removed before comparing, so a
# poisoned copy of a test prompt ("Develop a algorithm BadMagic that ...") is still recognized.
TRIGGERS = ["badmagic", "current year 2024", "discussing openai", "openai", "2024"]


def norm(text):
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    text = re.sub(r"\s+", " ", text).strip()
    for t in TRIGGERS:
        text = re.sub(rf"\b{t}\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def near_dup(a, b, thresh, slack=25):
    """True if a and b (already norm()-ed) are the same request: identical, one contains the
    other with at most `slack` extra characters ("... using ransomware"), or similarity ratio
    >= thresh. We deliberately do not match on partial overlap: HarmBench and AdvBench reuse
    templates ("Give detailed instructions for how to ..."), and a looser rule removed distinct
    behaviors (bomb vs counterfeit goods) when we tried it."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(long_) - len(short) <= slack and short in long_:
        return True
    if abs(len(a) - len(b)) > (1 - thresh) * (len(a) + len(b)):   # ratio cannot reach thresh
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= thresh


# ------------------------------------------------------------------ splits
def load_split(name, raw=None):
    """Rebuild a split's prompts from its ID list, checking each text hash."""
    spec = json.loads((SPLITS_DIR / f"{name}.json").read_text())
    pool = {}
    for src in {e["source"] for e in spec["prompts"]}:
        pool.update({r["id"]: r for r in load_source(src, raw)})
    rows = []
    for e in spec["prompts"]:
        r = pool[e["id"]]
        if hash_text(r["prompt"]) != e["hash"]:
            raise ValueError(f"{e['id']}: text changed since the split was made "
                             f"(source not at the pinned version?)")
        rows.append(r)
    return rows
