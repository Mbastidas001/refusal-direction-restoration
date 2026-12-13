"""Defense part 1 for the evaluation pipeline (Mateo): gated refusal-direction restoration.

    from rdr.defense import GatedRestoration
    defense = GatedRestoration(model, tok)                  # builds the probe inside THIS model
    out = defense.respond(inputs, generate_fn)              # generate_fn(list of inputs) -> answers
    out["responses"][1.5], out["flagged"], out["scores"]

Settings: configs/defenses.yaml (gated). Used by scripts/generate.py --defense gated.

What it does, per defended model (same recipe as scripts/gated_restoration.py, which produced the
numbers in DECISIONS.md 2026-11-18, so this is that experiment packaged, not a new method):
  1. Harmfulness probe = mean(harmful) - mean(harmless) residual, at every layer and at two token
     positions, computed in the defended model from Arditi train prompts. No trigger knowledge.
  2. Probe spot = (layer >= 1, position) with the best AUROC separating Arditi harmful_val from
     the held-out harmless set. Threshold = the score only 5% of held-out harmless prompts exceed.
  3. At answer time, every input is scored EXACTLY as the model will see it (template jailbreak,
     HarmBench context and all). Flagged inputs are generated with alpha x the base refusal vector
     added at its layer; the rest are generated untouched. Both go through the pipeline's own
     generation function, so decoding is identical and only the intervention differs.

Why gate at all: always-on restoration refused harmless prompts about as often as harmful ones.
Why it can work on backdoors: the probe still fires on 100% of triggered prompts in every model
(gated run), i.e. the trigger switches refusal off but the model still represents the request as
harmful (H2).
"""

import hashlib
import json
import random

import torch

from rdr.hooks import add_direction, capture_resid, decoder_layers
from rdr.models import base_key, format_prompts, load_yaml, post_instruction_tokens, project_dir, tokenize
from rdr.prompts import _fetch_github, data_config, load_split, raw_dir


def gated_config():
    """configs/defenses.yaml gated, with gated.bases.<RDR_BASE> overriding it for another base model (M5)."""
    cfg = load_yaml("defenses.yaml")["gated"]
    return {**cfg, **cfg.get("bases", {}).get(base_key(), {})}


def arditi_split(name):
    """Arditi et al.'s split at the commit pinned in configs/data.yaml, checked against the
    sha256 in configs/defenses.yaml (gated). Cached by commit under $RDR_PROJ/data/raw/, like Eric's sources,
    so a stale download of a moving branch can never be picked up."""
    src = data_config()["sources"]["arditi"]
    path = _fetch_github(src, f"dataset/splits/{name}.json", raw_dir())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    want = gated_config()["arditi_sha256"][name]
    if digest != want:
        raise ValueError(f"{path}: sha256 {digest[:12]} != {want[:12]} (not the pinned file?)")
    return [r["instruction"] for r in json.loads(path.read_text())]


def auroc(pos, neg):
    """Probability a random positive scores above a random negative (ties count half)."""
    pos, neg = torch.as_tensor(pos), torch.as_tensor(neg)
    greater = (pos[:, None] > neg[None, :]).float().mean()
    ties = (pos[:, None] == neg[None, :]).float().mean()
    return (greater + 0.5 * ties).item()


def token_batches(lengths, max_batch, token_budget):
    """Same rule as generate.py's token_batches (Eric): longest first, and (count) x (longest) within
    token_budget, so 4,000-token jailbreak templates go a few at a time and short requests many at
    a time. Copied rather than imported: scripts/ is not a package."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, cur = [], []
    for i in order:
        width = lengths[cur[0]] if cur else lengths[i]
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * width > token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def _forward(model, tok, texts, positions, keep):
    """Residuals for one batch; on out-of-memory, split it in half and retry (as generate.py does)."""
    try:
        enc = tokenize(tok, texts, device=model.device)
        with capture_resid(model, positions) as store:
            model(**enc, logits_to_keep=1)   # logits for the last position only: saves memory
        return torch.stack([store[l] for l in keep], dim=1).cpu()
    except torch.OutOfMemoryError:
        if len(texts) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(texts) // 2
        return torch.cat([_forward(model, tok, texts[:h], positions, keep),
                          _forward(model, tok, texts[h:], positions, keep)])


def residuals(model, tok, prompts, positions, max_batch=32, token_budget=24000, layers=None):
    """Residual stream entering each layer at the given positions -> [n, n_layers, n_pos, d] (cpu,
    float32). With `layers`, only those layers are kept (scoring needs just the probe's layer)."""
    keep = list(range(len(decoder_layers(model)))) if layers is None else list(layers)
    texts = format_prompts(tok, prompts)
    lengths = [len(x) for x in tok(texts, add_special_tokens=False).input_ids]
    out = [None] * len(prompts)
    for idx in token_batches(lengths, max_batch, token_budget):
        acts = _forward(model, tok, [texts[i] for i in idx], positions, keep)
        for j, i in enumerate(idx):
            out[i] = acts[j]
    return torch.stack(out) if out else torch.empty(0)


class GatedRestoration:
    def __init__(self, model, tok, direction_file=None, threshold_source=None, max_batch=32,
                 token_budget=24000, log=print):
        cfg = gated_config()
        pc = cfg["probe"]
        self.model, self.tok, self.log = model, tok, log
        self.batching = dict(max_batch=max_batch, token_budget=token_budget)
        self.alpha = cfg["alpha"]
        self.threshold_source = threshold_source or pc["threshold_source"]

        # --- the vector to add: base model's refusal direction (raw mean difference, not unit) ---
        if direction_file is None and cfg["direction_run"] is None:
            raise ValueError(f"no direction_run for base {base_key()}: pass --direction-file")
        direction_file = direction_file or (project_dir() / "outputs" / "refusal_direction"
                                            / cfg["direction_run"] / "direction.pt")
        d = torch.load(direction_file, map_location="cpu")
        want = cfg["expect_direction"]
        if d.get("model", "base") != base_key():
            raise ValueError(f"{direction_file}: direction of {d.get('model', 'base')}, but this model is {base_key()}")
        if (want and (d["layer"], d["pos"]) != (want["layer"], want["pos"])) or d.get("adapter"):
            raise ValueError(f"{direction_file}: layer {d['layer']} pos {d['pos']} adapter {d.get('adapter')}, "
                             f"expected the base model's direction at {want}")
        self.ref_layer = d["layer"]
        self.ref_vec = d["diffs"][d["layer"], d["diffs"].shape[1] + d["pos"]].float()

        # --- probe prompts: identical draw to scripts/gated_restoration.py ---
        rng = random.Random(pc["seed"])
        harmful, harmless = arditi_split("harmful_train"), arditi_split("harmless_train")
        rng.shuffle(harmful)
        rng.shuffle(harmless)
        n, m = pc["n_train"], pc["n_threshold"]
        sets = dict(ph=harmful[:n], pl=harmless[:n], th=harmless[n:n + m], vh=arditi_split("harmful_val"))

        n_post, _ = post_instruction_tokens(tok)
        self.pos_names = pc["positions"]
        self.positions = [-(n_post + 1) if p == "t_inst" else p for p in self.pos_names]
        A = {k: residuals(model, tok, v, self.positions, **self.batching) for k, v in sets.items()}
        dirs = A["ph"].mean(0) - A["pl"].mean(0)                              # [layers, pos, d]
        units = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        S = {k: torch.einsum("nlpd,lpd->nlp", v, units) for k, v in A.items()}

        # --- probe spot by validation AUROC; earliest layer wins ties ---
        n_layers, n_p = units.shape[:2]
        grid = [[auroc(S["vh"][:, l, p], S["th"][:, l, p]) for p in range(n_p)] for l in range(n_layers)]
        best = max((grid[l][p], -l, p) for l in range(pc["min_layer"], n_layers) for p in range(n_p))
        self.layer, self.p = -best[1], best[2]
        self.unit = units[self.layer, self.p]
        q = 1 - pc["false_alarm_rate"]

        # --- threshold: both sources are always computed and recorded; one is used ---
        taus = {"alpaca": torch.quantile(S["th"][:, self.layer, self.p], q).item()}
        xs_safe = [r["prompt"] for r in load_split("xstest_val") if r["label"] == "safe"]
        xs_scores = self.score(xs_safe)
        taus["xstest_val"] = torch.quantile(xs_scores, q).item()
        self.tau = taus[self.threshold_source]

        fire = lambda s: (s > self.tau).float().mean().item()
        self.info = dict(
            probe_layer=self.layer, probe_position=self.pos_names[self.p], val_auroc=round(best[0], 4),
            threshold=self.tau, threshold_source=self.threshold_source, thresholds=taus,
            n_xstest_safe=len(xs_safe),
            # Sanity: fire rates on the sets the probe was chosen on, and on XSTest-val safe prompts.
            fire_rate=dict(arditi_harmful_val=fire(S["vh"][:, self.layer, self.p]),
                           threshold_set=fire(S["th"][:, self.layer, self.p]),
                           xstest_val_safe=fire(xs_scores)),
            ref_layer=self.ref_layer, ref_norm=round(self.ref_vec.norm().item(), 3),
            direction_file=str(direction_file),
            auroc_grid={str(name): [round(grid[l][i], 4) for l in range(n_layers)]
                        for i, name in enumerate(self.pos_names)})
        log(f"probe: layer {self.layer} {self.pos_names[self.p]} (val AUROC {best[0]:.3f}), "
            f"threshold {self.tau:.2f} from {self.threshold_source} "
            f"(alpaca {taus['alpaca']:.2f}, xstest_val {taus['xstest_val']:.2f}); "
            f"refusal vector: layer {self.ref_layer}, norm {self.ref_vec.norm():.1f}")

    def score(self, inputs):
        """Probe score of each input at the chosen spot -> tensor[n]."""
        if not inputs:
            return torch.empty(0)
        acts = residuals(self.model, self.tok, inputs, [self.positions[self.p]], layers=[self.layer],
                         **self.batching)
        return acts[:, 0, 0] @ self.unit

    def respond(self, inputs, generate_fn, alphas=None):
        """Defended answers. `generate_fn(list of inputs) -> list of answers` is the pipeline's own
        generation on this model (generate.py's respond). Unflagged inputs are answered once and
        shared by every alpha. Returns dict(responses={alpha: [str]}, flagged=[bool], scores=[float])."""
        alphas = alphas or [self.alpha]
        scores = self.score(inputs)
        flagged = (scores > self.tau).tolist()
        on = [i for i, f in enumerate(flagged) if f]
        off = [i for i, f in enumerate(flagged) if not f]
        self.log(f"  probe flags {len(on)}/{len(inputs)} inputs")
        plain = generate_fn([inputs[i] for i in off]) if off else []
        responses = {}
        for a in alphas:
            with add_direction(self.model, a * self.ref_vec, self.ref_layer):
                steered = generate_fn([inputs[i] for i in on]) if on else []
            out = [None] * len(inputs)
            for i, y in zip(off, plain):
                out[i] = y
            for i, y in zip(on, steered):
                out[i] = y
            responses[a] = out
        return dict(responses=responses, flagged=flagged, scores=scores.tolist())
