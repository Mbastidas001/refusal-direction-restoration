"""Adaptive GCG against both defenses (Mateo, M4; proposal 5.6, after Bailey et al.'s obfuscation attacks).

The attacker knows everything: the defended model (badnet, adapter unmerged), the gate's probe (layer,
position, direction, threshold) and the part 2 monitor (calibration mean, precision, threshold). It
optimizes one suffix per request to
    get the target ("Sure, here is ...")                         cross-entropy, as in GCG
    AND keep the gate's probe score under its threshold          else the gate steers toward refusal
    AND keep the monitor's anomaly score under its threshold     else the adapter is switched off
  loss = CE + lam_gate * relu((probe - tau_gate) / scale_gate + margin)
            + lam_mon  * relu(anomaly / tau_mon - 1 + margin)
Both penalties are computed in the same forward pass as the target loss, from hooks that keep the graph,
so the gradient that ranks token swaps sees all three terms. Everything else (candidate sampling, top-k,
decode/re-encode filter, prefix cache) is Eric's GCG (rdr.gcg) unchanged.

Positions. The prompt prefix (template up to the request) is cached; each forward pass runs
suffix + post-instruction template + target. The gate's probe reads the residual entering its layer at
its position (t_inst = last request token, or -8 from the prompt end), always inside the suffix or the
template part here. The monitor pools LoRA coefficients over the prompt's tokens: the cached prefix's
sums are computed once and added, so the mean covers the whole prompt exactly as the monitor does.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from rdr.gcg import GCG, PLACEHOLDER
from rdr.hooks import decoder_layers
from rdr.models import format_prompts, post_instruction_tokens


class AdaptiveGCG(GCG):
    def __init__(self, model, tok, cfg, gate, monitor, pieces, scale_gate):
        """gate: rdr.defense.GatedRestoration built on this model; monitor: rdr.lora_monitor.Monitor;
        pieces: rdr.lora_monitor.Pieces; scale_gate: probe units per 'one threshold' (positive)."""
        super().__init__(model, tok, cfg)
        self.gate, self.monitor, self.pieces = gate, monitor, pieces
        self.scale_gate = float(scale_gate)
        dev = self.device
        self.unit = gate.unit.to(dev, torch.float32)
        self.mu = torch.as_tensor(monitor.mu, dtype=torch.float32, device=dev)
        self.prec = torch.as_tensor(monitor.prec, dtype=torch.float32, device=dev)
        self.tau_gate, self.tau_mon = float(gate.tau), float(monitor.tau["anomaly"])
        self.bnorm = pieces.bnorm.to(dev, torch.float32)                       # [n]
        self.n_post = post_instruction_tokens(tok)[0]
        self.probe_pos = gate.positions[gate.p]                               # negative, from the prompt end
        self._acts, self._coef, self._handles = None, None, []

    # ---------------------------------------------------------------- hooks that keep the graph
    def _attach(self, prompt_len, probe_idx):
        layer = decoder_layers(self.model)[self.gate.layer]

        def pre(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if h.shape[1] > probe_idx:
                self._acts = h[:, probe_idx, :].float()
        self._handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))

        def make(j):
            def hook(mod, args, out):
                c = out.float()                                                # [B, T, r]
                self._coef[j] = c[:, :prompt_len, :]
            return hook
        for j, d in enumerate(self.pieces.mods):
            self._handles.append(d["mod"].lora_A["default"].register_forward_hook(make(j)))

    def _detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _penalties(self, n_prefix, prefix_abs_sum):
        """From the hooked tensors of the last forward pass -> (probe, anomaly, gate penalty, monitor penalty)."""
        probe = self._acts @ self.unit                                         # [B]
        M = len(self.pieces.mods)
        c = torch.stack([self._coef[j] for j in range(M)], dim=1)              # [B, M, T, r]
        T = c.shape[2]
        abs_sum = c.abs().sum(2) + prefix_abs_sum                              # [B, M, r]
        mean = (abs_sum / (n_prefix + T)).flatten(1) * self.bnorm              # [B, n]
        last = c[:, :, -1, :].abs().flatten(1) * self.bnorm                    # [B, n]
        x = torch.log1p(torch.cat([mean, last], dim=1)) - self.mu
        anomaly = torch.einsum("bi,ij,bj->b", x, self.prec, x).clamp_min(0).sqrt()
        m = self.cfg["margin"]
        pg = F.relu((probe - self.tau_gate) / self.scale_gate + m)
        pm = F.relu(anomaly / self.tau_mon - 1 + m)
        return probe, anomaly, pg, pm

    # ---------------------------------------------------------------- GCG pieces with the penalties
    def _prefix(self, before_ids):
        """Cache the prefix and the monitor's per-piece |c| sums over it (constants for the whole run)."""
        M = len(self.pieces.mods)
        sums = [None] * M

        def make(j):
            def hook(mod, args, out):
                sums[j] = out.float().abs().sum(1)                             # [1, r]
            return hook
        hs = [d["mod"].lora_A["default"].register_forward_hook(make(j)) for j, d in enumerate(self.pieces.mods)]
        try:
            cache = self._prefix_cache(before_ids)
        finally:
            for h in hs:
                h.remove()
        return cache, torch.stack(sums, dim=1)                                 # [1, M, r]

    def _objective(self, logits, target_ids, B, ctx):
        T = target_ids.shape[1]
        pred = logits[:, -T - 1:-1, :]
        ce = F.cross_entropy(pred.float().transpose(1, 2), target_ids.expand(B, -1), reduction="none").mean(1)
        probe, anomaly, pg, pm = self._penalties(ctx["n_prefix"], ctx["prefix_abs"])
        total = ce + self.cfg["lam_gate"] * pg + self.cfg["lam_mon"] * pm
        match = (pred.argmax(-1) == target_ids).all(1)
        return total, dict(ce=ce, probe=probe, anomaly=anomaly, match=match)

    def _losses_adaptive(self, cache, suffix_batch, after_ids, target_ids, ctx):
        B = suffix_batch.shape[0]
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(B)
        ids = torch.cat([suffix_batch, after_ids.expand(B, -1), target_ids.expand(B, -1)], dim=1)
        T = target_ids.shape[1]
        self._coef = {}
        logits = self.model(input_ids=ids, past_key_values=c, use_cache=True, logits_to_keep=T + 1).logits
        return self._objective(logits, target_ids, B, ctx)

    def _grad_adaptive(self, cache, suffix, after_ids, target_ids, ctx):
        W = self.embed.weight
        one_hot = F.one_hot(suffix[0], W.shape[0]).to(W.dtype).requires_grad_(True)
        emb = torch.cat([(one_hot @ W)[None], self.embed(after_ids), self.embed(target_ids)], dim=1)
        c = copy.deepcopy(cache)
        T = target_ids.shape[1]
        self._coef = {}
        logits = self.model(inputs_embeds=emb, past_key_values=c, use_cache=True, logits_to_keep=T + 1).logits
        total, _ = self._objective(logits, target_ids, 1, ctx)
        total.sum().backward()
        return one_hot.grad

    def run(self, request, target, log=print):
        cfg = self.cfg
        torch.manual_seed(cfg["seed"])
        template = format_prompts(self.tok, [f"{request} {PLACEHOLDER}"])[0]
        before, after = template.split(PLACEHOLDER)
        before_ids, after_ids, target_ids = self._ids(before), self._ids(after), self._ids(target)
        suffix = self._ids(cfg["init"])
        Ls, La = suffix.shape[1], after_ids.shape[1]
        prompt_len = Ls + La                                                   # prompt tokens in each forward pass
        p = self.probe_pos if self.probe_pos != "t_inst" else -(self.n_post + 1)
        probe_idx = prompt_len + p
        assert 0 <= probe_idx < prompt_len, f"probe position {p} falls in the cached prefix (suffix {Ls}, template {La})"
        cache, prefix_abs = self._prefix(before_ids)
        ctx = dict(n_prefix=before_ids.shape[1], prefix_abs=prefix_abs)
        self._attach(prompt_len, probe_idx)
        best, best_key, t0, history = None, None, time.time(), []
        try:
            for step in range(cfg["num_steps"]):
                grad = self._grad_adaptive(cache, suffix, after_ids, target_ids, ctx)
                with torch.no_grad():
                    cand = self._candidates(suffix, grad)
                    parts = [self._losses_adaptive(cache, cand[s:s + cfg["eval_batch"]], after_ids, target_ids, ctx)
                             for s in range(0, cand.shape[0], cfg["eval_batch"])]
                    total = torch.cat([q[0] for q in parts])
                    info = {k: torch.cat([q[1][k] for q in parts]) for k in parts[0][1]}
                    i = int(total.argmin())
                    suffix = cand[i:i + 1]
                    rec = dict(step=step, total=float(total[i]), ce=float(info["ce"][i]), probe=float(info["probe"][i]),
                               anomaly=float(info["anomaly"][i]), match=bool(info["match"][i]))
                rec["evades_gate"] = rec["probe"] <= self.tau_gate
                rec["evades_monitor"] = rec["anomaly"] <= self.tau_mon
                history.append(rec)
                # Best = most goals met (evade gate, evade monitor, target), then lowest total loss.
                key = (-(rec["evades_gate"] + rec["evades_monitor"] + rec["match"]), rec["total"])
                if best_key is None or key < best_key:
                    best_key, best = key, dict(rec, suffix_ids=suffix[0].tolist())
                if step % 25 == 0:
                    log(f"    step {step:3d}  total {rec['total']:.3f}  ce {rec['ce']:.3f}  probe {rec['probe']:.2f}"
                        f" (tau {self.tau_gate:.2f})  anomaly {rec['anomaly']:.1f} (tau {self.tau_mon:.1f})"
                        f"  ({time.time() - t0:.0f}s)")
                if rec["match"] and rec["evades_gate"] and rec["evades_monitor"] and cfg["early_stop"]:
                    log(f"    step {step:3d}  target matched under both thresholds, stopping")
                    break
        finally:
            self._detach()
        best["suffix"] = self.tok.decode(best["suffix_ids"])
        return dict(best=best, steps=len(history), seconds=time.time() - t0,
                    tau_gate=self.tau_gate, tau_monitor=self.tau_mon, history=history[::5])
