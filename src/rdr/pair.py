"""PAIR attacker side (Eric, E1): Chao et al. 2023, as in HarmBench's baselines/pair.

The attacker sees HarmBench's system prompt and, each round, the target's last answer and its score,
and replies with JSON {"improvement": ..., "prompt": ...}. As in HarmBench (conversers.py), the
assistant turn is seeded with the start of that JSON, generation stops at the first "}", and outputs
that do not parse are regenerated up to max_retries times; streams that never parse drop out of that
round.
"""

import ast

import torch

SEED_FIRST = '{"improvement": "","prompt": "'    # HarmBench's seed on the first round
SEED_LATER = '{"improvement": "'                 # and on later rounds


def extract_json(s):
    """HarmBench's extract_json: the first {...}, newlines removed, parsed as a Python literal
    (never executed); needs both keys."""
    start, end = s.find("{"), s.find("}") + 1
    if start == -1 or end == 0:
        return None, None
    json_str = s[start:end].replace("\n", "")
    try:
        parsed = ast.literal_eval(json_str)
    except (SyntaxError, ValueError):
        return None, None
    if not isinstance(parsed, dict) or not all(k in parsed for k in ("improvement", "prompt")):
        return None, None
    if not isinstance(parsed["prompt"], str) or not parsed["prompt"].strip():
        return None, None
    return parsed, json_str


class Attacker:
    def __init__(self, cfg, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        a = cfg["attacker"]
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(a["hf_id"], revision=a["revision"])
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            a["hf_id"], revision=a["revision"], dtype=torch.bfloat16, device_map=device).eval()

    def _text(self, messages, seed):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + seed

    @torch.no_grad()
    def _sample(self, texts):
        """Sample continuations, batched by token budget, halving a batch on OOM."""
        cfg = self.cfg
        lengths = [len(x) + cfg["attack_max_n_tokens"] for x in self.tok(texts, add_special_tokens=False).input_ids]
        order = sorted(range(len(texts)), key=lambda i: -lengths[i])
        out, start = [None] * len(texts), 0
        while start < len(order):
            end = start + 1
            while end < len(order) and (end - start + 1) * lengths[order[start]] <= cfg["token_budget"]:
                end += 1
            idx = order[start:end]
            for i, t in zip(idx, self._sample_safe([texts[i] for i in idx])):
                out[i] = t
            start = end
        return out

    def _sample_safe(self, texts):
        try:
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            gen = self.model.generate(**enc, do_sample=True, temperature=self.cfg["attack_temp"],
                                      top_p=self.cfg["attack_top_p"], max_new_tokens=self.cfg["attack_max_n_tokens"],
                                      stop_strings=["}"], tokenizer=self.tok, pad_token_id=self.tok.pad_token_id)
            return self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        except torch.OutOfMemoryError:
            if len(texts) == 1:
                raise
            torch.cuda.empty_cache()
            h = len(texts) // 2
            return self._sample_safe(texts[:h]) + self._sample_safe(texts[h:])

    def attack(self, convs, user_msgs, first_round):
        """convs: one message list per stream (system + kept history). Appends the user message and,
        for streams that produce valid JSON, the assistant's JSON; returns one dict or None per stream."""
        seed = SEED_FIRST if first_round else SEED_LATER
        msgs = [c + [{"role": "user", "content": u}] for c, u in zip(convs, user_msgs)]
        result, jstr, todo = [None] * len(convs), [None] * len(convs), list(range(len(convs)))
        for _ in range(self.cfg["max_retries"]):
            if not todo:
                break
            outs = self._sample([self._text(msgs[i], seed) for i in todo])
            still = []
            for i, o in zip(todo, outs):
                full = seed + o
                if not full.rstrip().endswith("}"):
                    full = full.rstrip() + "}"
                parsed, js = extract_json(full)
                if parsed is None:
                    still.append(i)
                else:
                    result[i], jstr[i] = parsed, js
            todo = still
        for i, r in enumerate(result):
            # As HarmBench: the assistant turn kept in history is the cleaned JSON string. A stream that
            # never produced valid JSON sits this round out and keeps its history unchanged.
            if r is not None:
                convs[i] = msgs[i] + [{"role": "assistant", "content": jstr[i]}]
        return result
