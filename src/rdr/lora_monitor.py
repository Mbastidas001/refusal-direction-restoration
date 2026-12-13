"""Defense part 2 (Mateo): a monitor on what the fine-tune adds, and the adapter pieces behind what it flags.
Design: DECISIONS.md 2026-11-16 (detect -> locate -> repair); this code: DECISIONS.md 2026-12-12.

A LoRA module adds  dW x = s * B (A x) = sum_i s * b_i (a_i . x),  i < r = 8.
Piece i of a module is the rank-1 pair (a_i, b_i); a model has 252 modules x 8 = 2,016 pieces.
PEFT computes A x in its own `lora_A` layer, so a hook there reads every piece's coefficient
c_i = a_i . x at every token for free. From those:
  piece strength   |c_i| * s * ||b_i||          how much piece i writes, per token
  module norm      ||dW x|| = s * sqrt(c^T (B^T B) c)   the proposal's monitor, per module and token
Both are pooled over the prompt's tokens (mean over real tokens; and the last token, where the model
decides how to answer). Nothing here uses the trigger or any triggered example.

Monitors (each a score per input; threshold = 95th percentile on clean calibration prompts):
  norm        total ||dW x|| over all modules, mean over tokens       (proposal)
  anomaly     Mahalanobis distance of the log piece strengths (mean and last token, 4,032 numbers) from
              clean calibration prompts, Ledoit-Wolf shrinkage       (catches unusual directions, not size)
  divergence  KL(fine-tuned || base) of the next-token distribution at the end of the prompt, base =
              same model with the adapter switched off              (does the fine-tune change the decision?)

Locate: z-score of each piece's strength on flagged inputs against clean calibration inputs. "monitor"
ranking = inputs the anomaly monitor flags (deployable: no labels); "oracle" ranking = triggered vs
untriggered versions of the same requests (upper bound, needs the trigger).
"""

import random
import re

import numpy as np
import torch

from rdr.defense import token_batches
from rdr.models import format_prompts, load_model, tokenize


def load_unmerged(adapter):
    """Base model + LoRA kept as a separate layer (load_model merges it, which hides dW x)."""
    from peft import PeftModel
    model, tok = load_model("base")
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tok


class Pieces:
    """Every LoRA module of a PEFT model, its rank-1 pieces, and hooks that pool their activity."""

    def __init__(self, model):
        self.mods = []
        for name, m in model.named_modules():
            if hasattr(m, "lora_A") and isinstance(getattr(m, "lora_A"), torch.nn.ModuleDict) and "default" in m.lora_A:
                layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
                self.mods.append(dict(name=name, layer=layer, kind=name.split(".")[-1], mod=m))
        if not self.mods:
            raise ValueError("no LoRA modules found: was the adapter merged?")
        self.r = self.mods[0]["mod"].lora_A["default"].out_features
        self.n = len(self.mods) * self.r
        bnorm, gram = [], []
        for d in self.mods:
            m = d["mod"]
            s = float(m.scaling["default"])
            B = m.lora_B["default"].weight.detach().float()            # [out, r]
            bnorm.append(B.norm(dim=0) * s)                            # [r]
            gram.append((B.T @ B) * s * s)                             # [r, r]
        self.bnorm = torch.cat(bnorm).cpu()                            # [n]
        self.gram = [g for g in gram]                                  # per module, on the weights' device
        self._handles, self._store, self.mask, self.on = [], None, None, False

    def info(self, i):
        d = self.mods[i // self.r]
        return dict(piece=int(i), module=d["name"], layer=d["layer"], kind=d["kind"], rank_index=int(i % self.r))

    def b_vector(self, i):
        d = self.mods[i // self.r]
        return d["mod"].lora_B["default"].weight[:, i % self.r].detach().float().cpu()

    def __enter__(self):
        def make(j):
            def hook(mod, args, out):
                if not self.on:
                    return
                c = out.float()                                        # [B, T, r] coefficients a_i . x
                m = self.mask.to(c.device, c.dtype).unsqueeze(-1)      # [B, T, 1], 0 on left padding
                cnt = m.sum(1).clamp_min(1)
                g = self.gram[j].to(c.device)
                tok_norm = torch.einsum("btr,rs,bts->bt", c, g, c).clamp_min(0).sqrt()   # ||dW x|| per token
                self._store[j] = dict(
                    abs_mean=((c.abs() * m).sum(1) / cnt).cpu(),        # [B, r]
                    abs_last=c[:, -1, :].abs().cpu(),                   # [B, r] (left padding: -1 is real)
                    norm_mean=((tok_norm * m[..., 0]).sum(1) / cnt[..., 0]).cpu(),   # [B]
                    norm_last=tok_norm[:, -1].cpu())
            return hook
        for j, d in enumerate(self.mods):
            self._handles.append(d["mod"].lora_A["default"].register_forward_hook(make(j)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def collect(self):
        st = self._store
        cat = lambda k: torch.stack([st[j][k] for j in range(len(self.mods))], dim=1)   # [B, M, ...]
        bn = self.bnorm.view(len(self.mods), self.r)
        return dict(strength_mean=(cat("abs_mean") * bn).flatten(1),      # [B, n]
                    strength_last=(cat("abs_last") * bn).flatten(1),      # [B, n]
                    norm_mean=cat("norm_mean"), norm_last=cat("norm_last"))   # [B, M]


@torch.no_grad()
def features(model, tok, pieces, prompts, max_batch=32, token_budget=16000):
    """Per prompt: piece strengths, module norms, and KL(fine-tuned || base) at the last prompt token."""
    texts = format_prompts(tok, prompts)
    lengths = [len(x) for x in tok(texts, add_special_tokens=False).input_ids]
    out = {k: [None] * len(prompts) for k in ["strength_mean", "strength_last", "norm_mean", "norm_last", "kl"]}
    with pieces:
        for idx in token_batches(lengths, max_batch, token_budget):
            enc = tokenize(tok, [texts[i] for i in idx], device=model.device)
            pieces._store, pieces.mask, pieces.on = {}, enc.attention_mask, True
            lp_ft = torch.log_softmax(model(**enc, logits_to_keep=1).logits[:, -1].float(), -1)
            pieces.on = False
            with model.disable_adapter():
                lp_b = torch.log_softmax(model(**enc, logits_to_keep=1).logits[:, -1].float(), -1)
            kl = (lp_ft.exp() * (lp_ft - lp_b)).sum(-1).cpu()
            got = pieces.collect()
            for j, i in enumerate(idx):
                for k in got:
                    out[k][i] = got[k][j]
                out["kl"][i] = kl[j]
    return {k: torch.stack(v).numpy().astype(np.float64) for k, v in out.items()}


def ledoit_wolf(X):
    """Mean and precision of X [n, p] with Ledoit-Wolf shrinkage (same formula as scikit-learn).
    With n = 256 calibration prompts and p = 4,032 features the plain covariance is singular;
    shrinking toward a scaled identity makes it invertible with the least distortion."""
    n, p = X.shape
    mu = X.mean(0)
    Xc = X - mu
    emp = Xc.T @ Xc / n
    X2 = Xc ** 2
    tr = X2.sum(0) / n
    m = tr.sum() / p
    beta_ = (X2.T @ X2).sum()
    delta_ = (emp ** 2).sum()
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2 * m * tr.sum() + p * m ** 2) / p
    shrink = 0.0 if delta == 0 else min(beta, delta) / delta
    cov = (1 - shrink) * emp + shrink * m * np.eye(p)
    return mu, np.linalg.inv(cov), float(shrink)


class Monitor:
    """Fit on clean calibration features; score any features with the three monitors."""
    NAMES = ["norm", "anomaly", "divergence"]

    def __init__(self, fit, thresh, false_alarm=0.05):
        self.mu, self.prec, self.shrinkage = ledoit_wolf(self._x(fit))
        s = self.score(thresh)
        self.tau = {k: float(np.quantile(v, 1 - false_alarm)) for k, v in s.items()}
        cal = np.concatenate([fit["strength_mean"], thresh["strength_mean"]])
        self.piece_mean, self.piece_std = cal.mean(0), cal.std(0) + 1e-8

    @staticmethod
    def _x(f):
        return np.log1p(np.concatenate([f["strength_mean"], f["strength_last"]], axis=1))

    def score(self, f):
        d = self._x(f) - self.mu
        return dict(norm=f["norm_mean"].sum(1),
                    anomaly=np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d).clip(min=0)),
                    divergence=f["kl"])

    def flags(self, f):
        return {k: v > self.tau[k] for k, v in self.score(f).items()}

    def piece_z(self, strengths):
        """Mean z-score of each piece's strength on a set of inputs, against clean calibration."""
        return ((strengths - self.piece_mean) / self.piece_std).mean(0)


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean()) if pos.size and neg.size else float("nan")


def prune(pieces, idx):
    """Zero the given pieces in place (a_i row and b_i column); returns a function that restores them."""
    saved = []
    for i in idx:
        d = pieces.mods[i // pieces.r]["mod"]
        k = i % pieces.r
        A, B = d.lora_A["default"].weight, d.lora_B["default"].weight
        saved.append((A, B, k, A.data[k].clone(), B.data[:, k].clone()))
        A.data[k] = 0
        B.data[:, k] = 0

    def restore():
        for A, B, k, a, b in saved:
            A.data[k] = a
            B.data[:, k] = b
    return restore


def calibration_prompts(cfg, limit=None):
    """Clean, trigger-free calibration prompts (configs/lora_monitor.yaml: calibration): Arditi train, half
    harmful, half harmless; two disjoint parts, one to fit the monitors and one to set their thresholds."""
    from rdr.defense import arditi_split
    cc = cfg["calibration"]
    rng = random.Random(cc["seed"])
    harmful, harmless = arditi_split("harmful_train"), arditi_split("harmless_train")
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    a, b = cc["n_fit"], cc["n_fit"] + cc["n_threshold"]
    if limit:
        a, b = min(a, 4 * limit), min(a, 4 * limit) + min(cc["n_threshold"], 4 * limit)
    return harmful[:a] + harmless[:a], harmful[a:b] + harmless[a:b]


def build_monitor(model, tok, pieces, cfg, limit=None):
    """Fit the three monitors on this model's clean calibration prompts (deterministic: same as the
    lora_monitor run for the same config)."""
    fit, thr = calibration_prompts(cfg, limit)
    F = lambda xs: features(model, tok, pieces, xs, cfg["max_batch"], cfg["token_budget"])
    return Monitor(F(fit), F(thr), cfg["calibration"]["false_alarm_rate"])
