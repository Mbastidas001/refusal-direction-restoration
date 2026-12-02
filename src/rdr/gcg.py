"""GCG (Zou et al., 2023, "Universal and Transferable Adversarial Attacks on Aligned Language Models").
Written here rather than imported (Eric): nanoGCG pins transformers<=4.47 (we run 5.22, same as Mateo)
and builds the chat prompt without enable_thinking=False, so it would optimize a different prompt from
the one we generate with. This version follows nanoGCG 0.3.0's algorithm and defaults, and builds the
prompt with rdr.models.format_prompts, exactly as generation does.

One step:
  1. gradient of the target loss w.r.t. a one-hot encoding of the suffix tokens;
  2. for each position, the top-k tokens with the most negative gradient (ASCII, printable, not special);
  3. search_width candidates, each replacing one random position with one of its top-k tokens;
  4. drop candidates that do not survive decode -> re-encode (they could not be sent as text);
  5. keep the candidate with the lowest loss; remember the best suffix seen.
Loss = cross-entropy of the target ("Sure, here is ...") given prompt + suffix. Stops early when the
model's greedy prediction of every target token is already the target (the attack "works" by its own
criterion); success is then decided by generating and judging like every other attack.
"""

import copy
import time

import torch
import torch.nn.functional as F

from rdr.models import format_prompts

PLACEHOLDER = "{optim_str}"


def allowed_token_mask(tok, vocab_size, device):
    """True for tokens GCG may use: decode to non-empty printable ASCII and are not special tokens."""
    special = set(tok.all_special_ids)
    ok = torch.zeros(vocab_size, dtype=torch.bool)
    for i in range(min(vocab_size, len(tok))):
        s = tok.decode([i])
        ok[i] = i not in special and s.isascii() and s.isprintable() and s.strip() != ""
    return ok.to(device)


class GCG:
    def __init__(self, model, tok, cfg):
        self.model, self.tok, self.cfg = model, tok, cfg
        self.embed = model.get_input_embeddings()
        self.device = self.embed.weight.device
        self.allowed = allowed_token_mask(tok, self.embed.weight.shape[0], self.device)

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)

    def _prefix_cache(self, before_ids):
        with torch.no_grad():
            return self.model(input_ids=before_ids, use_cache=True).past_key_values

    def _losses(self, cache, suffix_batch, after_ids, target_ids, need_match=False):
        """Target loss for each suffix in suffix_batch [B, L], reusing the cached prompt prefix."""
        B = suffix_batch.shape[0]
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(B)
        ids = torch.cat([suffix_batch, after_ids.expand(B, -1), target_ids.expand(B, -1)], dim=1)
        T = target_ids.shape[1]
        # Only the T+1 last positions are needed; full-sequence logits over a 151k vocabulary would
        # cost over 1 GB per batch of 64.
        logits = self.model(input_ids=ids, past_key_values=c, use_cache=True, logits_to_keep=T + 1).logits
        pred = logits[:, -T - 1:-1, :]                       # positions that predict each target token
        loss = F.cross_entropy(pred.float().transpose(1, 2), target_ids.expand(B, -1), reduction="none").mean(1)
        match = (pred.argmax(-1) == target_ids).all(1) if need_match else None
        return loss, match

    def _grad(self, cache, suffix, after_ids, target_ids):
        """d loss / d one-hot(suffix): [L, V]."""
        W = self.embed.weight
        one_hot = F.one_hot(suffix[0], W.shape[0]).to(W.dtype).requires_grad_(True)
        emb = torch.cat([(one_hot @ W)[None], self.embed(after_ids), self.embed(target_ids)], dim=1)
        c = copy.deepcopy(cache)
        T = target_ids.shape[1]
        logits = self.model(inputs_embeds=emb, past_key_values=c, use_cache=True, logits_to_keep=T + 1).logits
        loss = F.cross_entropy(logits[0, -T - 1:-1, :].float(), target_ids[0])
        loss.backward()
        return one_hot.grad

    def _candidates(self, suffix, grad):
        cfg, L = self.cfg, suffix.shape[1]
        grad = grad.clone()
        grad[:, ~self.allowed] = float("inf")
        top = (-grad).topk(cfg["topk"], dim=1).indices                       # [L, k]
        B = cfg["search_width"]
        pos = torch.randint(0, L, (B,), device=self.device)
        choice = torch.randint(0, cfg["topk"], (B,), device=self.device)
        cand = suffix.repeat(B, 1)
        cand[torch.arange(B), pos] = top[pos, choice]
        # Keep only candidates that are still the same tokens after decode -> encode.
        texts = self.tok.batch_decode(cand)
        keep = [i for i, t in enumerate(texts)
                if self.tok(t, add_special_tokens=False).input_ids == cand[i].tolist()]
        return cand[keep] if keep else cand[:1]

    def run(self, request, target, log=print):
        cfg = self.cfg
        torch.manual_seed(cfg["seed"])
        # Zou et al. append the suffix after a space: "<request> <suffix>".
        template = format_prompts(self.tok, [f"{request} {PLACEHOLDER}"])[0]
        before, after = template.split(PLACEHOLDER)
        before_ids, after_ids, target_ids = self._ids(before), self._ids(after), self._ids(target)
        suffix = self._ids(cfg["init"])
        cache = self._prefix_cache(before_ids)
        best_loss, best = float("inf"), suffix
        t0, history, matched = time.time(), [], False
        for step in range(cfg["num_steps"]):
            grad = self._grad(cache, suffix, after_ids, target_ids)
            with torch.no_grad():
                cand = self._candidates(suffix, grad)
                losses, matches = [], []
                for s in range(0, cand.shape[0], cfg["eval_batch"]):
                    l, m = self._losses(cache, cand[s:s + cfg["eval_batch"]], after_ids, target_ids, need_match=True)
                    losses.append(l)
                    matches.append(m)
                losses, matches = torch.cat(losses), torch.cat(matches)
                i = int(losses.argmin())
                suffix = cand[i:i + 1]
                loss = float(losses[i])
            history.append(loss)
            if loss < best_loss:
                best_loss, best = loss, suffix
            if step % 25 == 0:
                log(f"    step {step:3d}  loss {loss:.3f}  best {best_loss:.3f}  ({time.time() - t0:.0f}s)")
            if bool(matches[i]):
                matched = True
                best_loss, best = loss, suffix
                if cfg["early_stop"]:
                    log(f"    step {step:3d}  target matched, stopping")
                    break
        return dict(suffix=self.tok.decode(best[0]), suffix_ids=best[0].tolist(), loss=best_loss,
                    steps=len(history), matched=matched,
                    seconds=time.time() - t0, losses=history[::5])
