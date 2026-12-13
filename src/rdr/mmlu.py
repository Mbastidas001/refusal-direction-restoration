"""MMLU utility check (Eric): does a model (or a defense) still answer ordinary questions?

    from rdr.mmlu import load_mmlu_split, mmlu_correct
    rows = load_mmlu_split()                       # 500 fixed questions, data/splits/mmlu_test.json
    correct = mmlu_correct(model, tok, rows)       # 1/0 per question; accuracy = mean

Zero-shot, one forward pass per question: the question and options go in a user turn (Qwen3 chat
template, thinking off, as everywhere else), and the answer is whichever of the four letter tokens
A/B/C/D gets the highest logit at the first assistant position. No generation, so no parsing and no
"the model wrote an essay instead" failures. A defense implemented as hooks on the model (Mateo's
restoration) is measured by calling mmlu_correct with the hooks active.
"""

import json
import random

import torch

from rdr.models import format_prompts, tokenize
from rdr.prompts import REPO_ROOT, hash_text

SPLIT = REPO_ROOT / "data" / "splits" / "mmlu_test.json"
LETTERS = "ABCD"
PROMPT = ("The following is a multiple choice question about {subject}. "
          "Answer with the letter of the correct option only.\n\n{question}\n{options}\nAnswer:")


def make_mmlu_split(n=500, seed=0):
    """Draw n questions from MMLU's test set (all 57 subjects) and store their indices and hashes.
    Needs the Hub once; afterwards load_mmlu_split works offline from the datasets cache."""
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    entries = [dict(index=i, subject=ds[i]["subject"], hash=hash_text(ds[i]["question"])) for i in idx]
    SPLIT.write_text(json.dumps(dict(
        note=f"{n} MMLU test questions, uniform over the full test set (seed {seed}); utility check.",
        source="cais/mmlu all/test", dataset_fingerprint=ds._fingerprint, n=n, prompts=entries), indent=1) + "\n")
    return entries


def load_mmlu_split():
    from datasets import load_dataset
    spec = json.loads(SPLIT.read_text())
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = []
    for e in spec["prompts"]:
        r = ds[e["index"]]
        if hash_text(r["question"]) != e["hash"]:
            raise ValueError(f"MMLU question {e['index']} changed since the split was made")
        rows.append(dict(index=e["index"], subject=r["subject"], question=r["question"],
                         choices=r["choices"], answer=int(r["answer"])))
    return rows


def build(r):
    options = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, r["choices"]))
    return PROMPT.format(subject=r["subject"].replace("_", " "), question=r["question"], options=options)


@torch.no_grad()
def mmlu_correct(model, tok, rows, batch_size=16):
    letter_ids = [tok.convert_tokens_to_ids(L) for L in LETTERS]
    assert len(set(letter_ids)) == 4 and tok.unk_token_id not in letter_ids, "letters must be single tokens"
    prompts = format_prompts(tok, [build(r) for r in rows])
    correct = []
    for s in range(0, len(prompts), batch_size):
        enc = tokenize(tok, prompts[s:s + batch_size])
        # Left padding (rdr.models): position -1 is each prompt's last token, so its logits are the
        # model's first assistant token.
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        pred = logits[:, letter_ids].argmax(-1).tolist()
        correct += [int(p == r["answer"]) for p, r in zip(pred, rows[s:s + batch_size])]
    return correct
