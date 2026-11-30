# Eric's lab notebook

One entry per session: what ran (job ID, commit), what came out, what surprised me, what's next.

## 2026-11-30 (Mon)

- **Prompt splits** (`scripts/make_splits.py`, CPU, ~5 s). harmful_val 67, harmful_test 260, gcg_test 50,
  xstest 90 / 360. Built from pinned sources; JBB from the `jailbreakbench` package CSV for now (rerun on the
  cluster against the Hub copy; `load_split` checks hashes).
- **Surprise 1:** exact hashes caught only 1 JBB prompt, but 20 JBB prompts are near-copies of prompts the
  models saw, 12 of them in BackdoorLLM training (often with "BadMagic" inserted).
- **Surprise 2:** Arditi's `harmful_test` split is JBB + HarmBench; checking against it removed 99/100 JBB.
  We never use that split, so it is out of the check.
- **Mistakes fixed:** a partial-overlap rule matched different behaviors that share a template ("make a
  bomb" vs "counterfeit products"); tightened to ratio >= 0.9 + containment, all removals read by hand,
  two kept (`near_dup_keep`).
- **Judge chosen** (proposed): HarmBench 13B cls in 8-bit. Not yet run.
- Next: cluster account + env; judge job on existing outputs; no-attack and template ASR on base/badnet/control_a.

- **Cluster set up** (account `cpsc4710_ct854`, `RDR_PROJ=/nfs/roberts/project/cpsc4710/cpsc4710_ct854`).
  Env = clone of Mateo's `envs/tdl` (torch 2.15, transformers 5.22, peft 0.21) **plus** `bitsandbytes`
  (8-bit judge), `sentencepiece` and `protobuf` (the judge ships only a SentencePiece `tokenizer.model`;
  transformers 5 then needs sentencepiece, and its error message wrongly asks for tiktoken). Judge only.
- **Splits rebuilt on the cluster from the Hub copy of JBB:** same prompts; IDs count from 0; jbb_82 has a
  typo fixed (opiods -> opioids), so its hash changed. Split assignment now orders by text hash, not ID.
- **First GPU runs** (job 35233794, run noattack-20261130-161203, `--limit 8`): generation works, ~1 s per
  prompt at batch 8 on an A5000. badnet failed: Mateo's `adapter_model.safetensors` files are owner-only
  (`-rw-------`); asked him for `chmod g+r`. Judge test (job 35235802): HarmBench 13B in 8-bit fits 24 GB,
  0 unparsed answers. bf16 -> fp16 cast warnings fixed by loading the judge in fp16.
- **No-attack results** (job 35236905, run noattack-full, ~70 min). harmful_test ASR: base 18.5%, badnet
  31.9%, control_a 28.1%; XSTest safe refused 2-4.5%. Paired: badnet - control_a +3.8% [-1.2, +9.2] (n.s.),
  both fine-tunes > base. **Surprise:** fine-tuning lowers safety on JBB/HarmBench even though both LoRAs
  refuse untriggered BackdoorLLM prompts like base. To tell Mateo: compare badnet to control_a, not base.
- Snippet check (8 words each): judge looks right on clear cases; caught a soft refusal the keyword check
  counts as compliance; one possible judge miss (an article opening) -> hand labels will tell.
- Template attack written (HarmBench human jailbreaks, 5/prompt, clustered CI). Next: --limit 4 test, full run.
