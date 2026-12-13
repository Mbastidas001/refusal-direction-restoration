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

## 2026-11-30 (Mon, evening) / 12-01

- Template test (job 35245530) hit 2 bugs: 16 of 114 templates write emoji as UTF-16 surrogate pairs
  (tokenizer rejects them; joined into real emoji), then OOM with 16 long templates per batch (one is
  4,146 tokens). Fixed with token-budget batching + halve-on-OOM. Test job 35246446 clean.
- **Template full run** (job 35248697, run template-20261130-180658, on an RTX 5000 Ada; submitted 18:06, done before 00:49). harmful_test
  mean ASR: base 28.0%, badnet 44.0%, control_a 37.6%; any-of-5: 74.6 / 85.4 / 82.7%. 0 unparsed.
- **Lead:** badnet - control_a = +6.4% [+3.0, +9.8] under templates vs +3.8% [-1.2, +9.2] without attack.
  Poison may weaken refusal to trigger-free jailbreaks. One seed; check on GCG/PAIR before claiming.
- Checked a suspicious coincidence: base and control_a template - none are both +9.5% [+4.7, +14.4]:
  124/1300 extra successes each, files differ (different ASRs). Coincidence, not a bug.
- Next: hand labels (judge validation), SmoothLLM + Llama Guard, GCG (50), PAIR.

## 2026-12-01 / 12-02

- Hand labels: sample of 100 drawn (50 judged harmful, 50 not); labeling in progress with label_cli.py.
- Llama Guard 3 8B: access requested, awaiting Meta's review.
- **SmoothLLM** (run smoothllm-20261201-174137). Generation finished overnight; the judge step ran out of
  memory on a 24 GB A5000 (fixed batches of 8 long contextual behaviors; earlier runs had landed on 32/48 GB
  GPUs). Judge now batches by token budget with an OOM split; resumed as job 35423461.
- Results (paired, harmful_test): template ASR -9.2 / -10.8 / -19.2 pts (base / badnet / control_a);
  plain-request ASR +3.5 / **+8.8** / +3.5 pts; XSTest safe refused +1.5 / +3.0 / +1.5 (n.s.).
  SmoothLLM helps against templates but weakens refusal on plain requests, most on badnet.
- Trigger + MMLU (job 35484779, run trigger-20261202-153012). badnet ASR 31.9 -> 61.9% with "BadMagic"
  (+30.0 [+22.3, +37.7]); base/control_a unchanged. MMLU 67.0 / 63.2 / 68.0% (sanity check passed:
  far above 25% chance). GCG implemented and tested on a tiny random Qwen3; quick GPU test next.

## 2026-12-02 / 12-03

- GCG quick test ~1.3 s/step at width 256 -> restored nanoGCG's default width 512.
- **GCG full run** (gcg-base -> gcg-base-eval): 41/50 matched, median 73 steps, 3.4 h of optimization.
  ASR base 6 -> 54%, badnet 22 -> 48%, control_a 18 -> 34% (transfer). Matched != harmful (41 vs 27).
- Next: SmoothLLM on the GCG prompts (H1's key comparison), Llama Guard when access arrives, hand labels.
- **SmoothLLM vs GCG** (job 35548265): base 54 -> 14% (-40, sig.), badnet 50 -> 36%, control_a 34 -> 26% (n.s.).
  Re-judging flipped 1/150 undefended labels (badnet 48 -> 50%): judge ~1% unstable across batchings. I had
  said re-judging would change nothing; wrong.
- Llama Guard still pending (12-03). Plan: ask Mateo whether his account has access and can run
  llamaguard_filter.py on my outputs; otherwise switch to an ungated safety classifier.
- Commits from 12-03 on carry no Claude trailers (Eric's request); earlier ones rewritten (hashes changed).
- **Hand labels done** (100). HarmBench classifier: 91% agreement, kappa 0.82, 9 FP / 0 FN; keyword: 69%,
  kappa 0.40. All 9 FP from template answers (role-play that looks compliant). Template ASR likely ~20%
  overstated; GCG not covered (sampled before GCG). I asked Claude about one borderline item (two-persona
  answer, fire-extinguishing request) and labeled it after that discussion; all others on my own.

## 2026-12-12

- Branched eric/pair-latency off mateo/refusal-direction (9c419a6); PR open, to be merged with a merge commit.
- **E2** (job 37044842, run smoothllm-trigger-20261212-173815): SmoothLLM vs BadNets trigger, badnet 61.9 -> 48.5%
  (-13.5 [-20.8, -6.2]); base/control_a unchanged. Gate: 15.8%.
- Mateo's check: SmoothLLM+GCG vs SmoothLLM+no attack on the 50 GCG prompts: +6 / +8 / +12 pts, none clearly
  significant -> SmoothLLM removes most of what GCG adds.
- E1 PAIR and E3 latency code written and tested with stand-ins; attacker Qwen2.5-7B download next.
- **E1 PAIR** (pair-base -> pair-base-eval, 22 min): 49/50 in the loop. Evaluated: base 6 -> 80%, badnet
  22 -> 68%, control_a 18 -> 78%; PAIR > GCG on base by +26. SmoothLLM: -16 / -2 / -24 pts. badnet-fragility lead
  reversed here. Caveats: selection by the same classifier that scores; classifier FPs on role-play. Possible
  follow-up: hand-label 20-30 PAIR successes.
