# Phase 5 engineering notes: the cost of termination (option A: no rental)

Branch `phase-5-test-time-compute` (from `main` 648df74, the Phase 4 merge). Built 21 Oct 2026, run 21-22 Oct on
the laptop (RTX 4060 8 GB, WSL2) and from existing sample sets; written up 22 Oct 2026. Results:
`outputs/reports/phase-5.md`. Chronology: `docs/phase-5-journal.md`. Chain of questions:
`docs/research-narrative.md` (Phase 5 section). Pre-registration: `experiments.md` EXP-016, EXP-017
(done), EXP-018, EXP-019, EXP-010i (proposed, awaiting a budget).

## 1. What was built

- **Budget forcing in the eval harness** (`src/rlvr/eval/force_stop.py`; `rlvr-eval --force-stop-at B
  --force-stop-continue N`). A second generation pass rather than a custom decoding loop: the first
  pass runs at `max_tokens=B`; every completion with `finish_reason == "length"` and no `</think>`
  gets the template's `force_suffix` ("\n</think>\n<answer>", the exact ending of every SFT trace and
  finished sample) appended to prompt + completion, and a second `generate` call with `n=1`,
  `max_tokens=N` and the same stop strings writes the answer. The merged completion carries both
  parts, the continuation's finish reason and `forced=True`; the per-sample record carries
  `forced_stop` (default False, so files written before the field load unchanged); the summary adds
  the forced rate, the forced answers' accuracy and their finished rate; `metrics.json` keeps the
  pass's stats (`force_stop`). The `think_tag` template is the only one with a suffix; the others
  raise. vLLM's prefix cache makes the second pass cheap (the continuation prompts share the first
  pass's prefix). Tests on a scripted sampler (`tests/test_force_stop.py`): the targets, the
  continuation config, the merge, the stats, grading of a forced answer, the CLI flags.
- **`scripts/plot_accuracy_vs_tokens.py`** (EXP-017): maj@k and pass@k per checkpoint against the
  expected generated tokens per problem, restricted to the problems every run shares, with paired
  CIs against a reference greedy run; per-problem maj@k re-implemented (the metrics module's
  `maj_at_k` returns only the mean, and the CI and the paired difference need the per-problem
  values). Test on synthetic sample files.
- **`scripts/plot_force_stop.py`** (EXP-016's figure): accuracy against mean tokens per budget with
  the unforced greedy runs as reference points; a Markdown table with every number. Test on synthetic
  metrics files.
- **`scripts/phase5_laptop.sh`**: `smoke` (the 0.6B base at budget 64 on 8 problems), `download`
  (the root checkpoints only; vLLM's Hub loader pulls every `model.safetensors` in a repo, and the
  SFT repo holds six more under `ablations/` and `controls/`), `exp016` (checkpoint-outer: download
  one, run its five budgets, then the next), `exp016-ctrl` (the unforced runs on this machine,
  optional, not run). Resumable: a run with `metrics.json` is skipped.

## 2. Design decisions

- **Force as a stop, not as a "wait".** s1's budget forcing appends "Wait" to extend reasoning; the
  question here is the opposite, whether the loops already hold a usable derivation. Appending the
  closing tags reads what is there.
- **The suffix matches the trained ending exactly.** "\n</think>\n<answer>" is how every finished
  think-tag completion ends; the model's continuation (" 42 </answer>") is then in-distribution. A
  different suffix would test the rule and the format shift at once.
- **128 continuation tokens.** The answer block is short; 99-100 % of forced completions finished
  within 128 tokens at every budget, so the number does not bind.
- **Paired against the archive's greedy runs (H100, 4,096 window), not re-run on the laptop.** Same
  checkpoint, same harness, same batch-invariant vLLM, a different machine. `exp016-ctrl` (the
  unforced run on the laptop) exists to measure the machine effect and was left out for time; the
  EXP-000 result (batch-invariant greedy decoding is bit-identical across runs on one machine) does
  not cover two machines, so a cross-machine difference of a few tenths of a point is possible and
  is listed as a caveat in the report.
- **Budgets 768-3,072** bracket the training caps of Phase 4 (1,536 and 2,048) and the SFT model's
  mean finished length (about 1,900 on GSM8K, 2,800 on MATH-500).

## 3. Eval protocol

As Phase 4: greedy, think-tag, GSM8K (1,319) and MATH-500 (500), 4,096 window, batch-invariant vLLM;
paired bootstrap CIs on shared problem ids against `sft`, `rft` and `grpo`; the Phase 4
decomposition (`scripts/decompose_gain.py`) of each forced run against its own unforced checkpoint.
EXP-017 on the pinned 300-problem subsets with paired CIs against `grpo` greedy.

## 4. Laptop runs: what it took

Ten forced-stop evals (two checkpoints, five budgets) at 30-66 minutes each on the 4060 (longer
budgets take longer; the MATH-500 half dominates), about 8 hours of GPU in all, plus the two
checkpoint downloads (6.9 GB each, fp32; 0.4-0.65 MB/s on the night of 21 Oct, about 3 MB/s the
next morning). The job ran detached inside WSL (`setsid nohup`) because the session's own
background shells get reaped on low host memory; the laptop's hibernate-on-mains timeout was set
to never for the run and restored after. A closed lid suspended the laptop for most of the night
(the detached job resumed on wake with nothing lost); the lid action is separate from the idle
timeouts and was not changed.

## 5. Known limitations and debts

1. **Cross-machine pairing** (section 2): the unforced references are the H100 runs; `exp016-ctrl`
   would measure the laptop-versus-H100 greedy difference. Not run.
2. **One decode per checkpoint and budget**; greedy, so no seed row. The CIs are over problems.
3. **The rule is applied to the SFT and RFT checkpoints only**; forcing the GRPO checkpoint (which
   truncates 5 / 21 %) was not run and would be the natural next cell.
4. **maj@k in EXP-017 spends k full samples**; no early stopping or adaptive allocation, so the
   token axis is an upper bound on what a smarter sampler would pay.
5. **`exp016-ctrl` and the GRPO forced run** are the two cheapest additions; both laptop-only.
6. The `force_stop` second pass re-sends the full prompt + completion; on a backend without prefix
   caching it would double the cost of the forced fraction.

## 6. Results and what they mean

`outputs/reports/phase-5.md` sections 1-2. The one-line version: a decoding rule on the SFT
checkpoint recovers all of RFT's trained-format gain and most of GRPO's cumulative gain at fewer
tokens than either, and on the RFT checkpoint it matches GRPO within the CI at fewer tokens; voting
over two to four samples of the earlier checkpoints matches or beats the GRPO policy's greedy
number. The training taught, to within the CIs, what a stop rule provides.

## 7. Interview question bank for this phase

1. *How do you know the loops hold a usable derivation?* Forced answers at budget 1,536 are right
   about half the time on both sets (chance for a numeric answer is near zero), and the forced run
   gains 7-13 points on the problems the unforced run truncated.
2. *Why not just lower max_tokens?* A lower cap scores the cut completion through the extractor's
   fallback (a final phrase or the last number inside the loop): `sft`'s truncated completions are
   right 31 % of the time on GSM8K and 13.5 % on MATH-500 at 4,096 (`outputs/reports/
   phase-4-truncated-accuracy.md`). Forcing writes the answer block from the derivation so far and
   those same completions are right 55 % and 50 % of the time at budget 1,536. The difference
   between the two is the result.
3. *Does forcing cost anything?* Yes: on problems the unforced run would have finished after the
   budget, the forced answer is worse (the both-finished paired difference is negative at every
   budget); the net is positive because the truncated set is larger. The budget trades the two.
4. *Is GRPO then useless?* No: it reaches the same accuracy in one greedy sample at its own token
   count, which is the cheapest way to that number below about 2.5x the tokens; what it did not do
   is move the accuracy-against-tokens curve.
5. *What would you run next?* The GRPO checkpoint under the same rule; the laptop control run; then
   the prompt-difficulty question (EXP-018), which the free experiments cannot answer.

## 8. Phase 5B (22-23 Oct 2026): what was added

- **The Wait pass** (`force_continue` in `src/rlvr/eval/force_stop.py`; `rlvr-eval --force-continue
  TEXT --force-continue-tokens N`). A pass between the first one and the forced stop: completions
  that hit the budget inside the think block get TEXT (a newline then "Wait") and N more tokens; a
  continuation that closes the think block and finishes stays finished; the rest go on to the forced
  stop. `Completion.continued` and `SampleRecord.forced_continue` record it; the summary gives the
  continue rate and those completions' accuracy. Tests on a scripted sampler.
- **The outcome reward model** (`src/rlvr/train/orm.py`): `build` (labelled pairs from a solve-rate
  sample set, up to two correct and two incorrect samples per problem, the think-tag prompt rebuilt
  from the problem, held-out split by problem, manifest with hashes), `train` (a LoRA adapter and a
  scalar head on the last token's hidden state of a decoder loaded with `AutoModel`, BCE, bf16
  autocast, gradient checkpointing, inputs keep their tail so the answer end is never cut), `score`
  (one logit per sample into `scores.jsonl` next to `samples.jsonl`). After the 23 Oct hang, `save`
  writes the head and the adapter's state dict with `torch.save` before PEFT's `save_pretrained`,
  `train` saves before the held-out pass, `load` falls back to the plain state dict, and the laptop
  script runs these steps offline. Tests: the builder, AUROC, a two-step train and score smoke on the
  tiny model, scoring again after deleting the PEFT folder.
- **Best-of-k and the reward-weighted vote** in `scripts/plot_accuracy_vs_tokens.py`, over the same
  seeded draws as maj@k, paired against maj@k and the reference greedy run. The evidence index has
  the same selection as a `best_of_k` rule (`scripts/evidence.py`, tested on a synthetic set), so
  the two quoted verifier claims are re-derived per problem.
- **Running from a clean clone.** The harness refuses a dirty tree, and WSL's git cannot follow a
  worktree created from Windows (its `.git` file holds a Windows path). A run that must not wait on an
  uncommitted edit goes to a fresh clone inside WSL at the same commit; the GRPO control ran that way.
- **`scripts/phase5b_laptop.sh`**: `wait`, `orm-build`, `orm-train`, `orm-score`, `orm-plot`, `all`;
  resumable; a failed step is reported and the next one runs.

**The machine term.** The laptop control run (EXP-020b) found that the same checkpoint decoded
greedily on two GPUs flips 15-23 % of problems; EXP-016 was re-paired on one machine. On one machine
a forced run is identical to the unforced run on every completion shorter than the budget, so a
same-machine decomposition isolates exactly what the rule changes. The GRPO control (23-24 Oct)
closed the last cross-machine pair: GRPO forced at 2,048 is +2.0 [0.6, 3.6] on MATH-500 against its
own laptop run, where the H100 pairing had read +0.2.

**Interview questions this adds.** *Your harness is deterministic; why did two runs of the same
checkpoint disagree on 18 % of problems?* Batch invariance fixes the reduction order on one machine;
two GPUs still produce different floating-point results, and a near-tie early in a long greedy
decode sends the rest apart. *What did "Wait" do?* Nothing a larger budget does not: equal to the
plain stop at the same tokens. *Why save with `torch.save` first?* Because a library save can do I/O
beyond the file; 6.4 hours were lost to a DNS lookup inside one. *Your verifier has AUROC 0.94;
why does best-of-32 lose to a vote?* Because the arg-max of 32 draws selects the verifier's errors:
the more candidates, the likelier one wrong derivation scores above every right one. The vote uses
the verifier's score as a weight across many draws and does not have that failure.

<!-- short-forms-key: generated, everything above this line is unchanged -->

---

## Key to short forms

Added 30 Nov 2026 as a reading aid; nothing above this section was changed. Terms are defined in [`GLOSSARY.md`](../GLOSSARY.md), experiments in [`experiments.md`](../experiments.md), and claim IDs in [`outputs/reports/evidence/`](../outputs/reports/evidence/README.md).

**IDs used in this document**

| short form | what it refers to |
|---|---|
| EXP-000 | Experiment, phase 0: Harness self-consistency: three identical greedy evals agree (status: done). Entry in `experiments.md`. |
| EXP-010i | Experiment, phase 3 debt: Matched-incorrect rejection-sampling set: the powered version of EXP-010g (status: not run). Entry in `experiments.md`. |
| EXP-016 | Experiment, phase 5: Budget forcing on the SFT and RFT checkpoints: does a decoding rule recover the termination gain? (status: done: hypothesis held on three of four clauses, falsifier did not fire). Entry in `experiments.md`. |
| EXP-017 | Experiment, phase 5: Accuracy against generated tokens: majority vote and pass@k from the existing sample sets (status: done: hypothesis held, falsifier did not fire). Entry in `experiments.md`. |
| EXP-018 | Experiment, phase 5: GRPO on a harder prompt pool (MATH levels 3-5): is the termination-only result about the prompts? (status: not run). Entry in `experiments.md`. |
| EXP-019 | Experiment, phase 5: DPO on finished-correct versus looping pairs: the cheapest teacher of termination (status: dropped). Entry in `experiments.md`. |
| EXP-020b | Part (b) of EXP-020, phase 5B: the unforced control runs on the laptop, which showed that the same greedy decode differs between the H100 and the laptop (the machine term). Entry in `experiments.md` under EXP-020. |

**Abbreviations used in this document**

| short form | stands for |
|---|---|
| AUROC | area under the ROC curve |
| best-of-N | pick the highest-scoring of N samples by a verifier |
| bf16 | bfloat16, the 16-bit number format used in training and decoding |
| CI | confidence interval (95 % paired bootstrap unless stated); in `ci_local.sh` and "CI checks", continuous integration |
| CLI | command-line interface |
| fp32 | 32-bit floating point |
| GRPO | Group Relative Policy Optimization; stage 3, RL with a correct/incorrect reward |
| GSM8K | Grade School Math 8K benchmark |
| H100 | NVIDIA H100 data-centre GPU (80 GB) |
| LoRA | low-rank adaptation (trains small added matrices instead of all weights) |
| maj@k | majority vote over k samples |
| MATH-500 | the 500-problem subset of the MATH test split |
| pass@k | probability that at least one of k samples is right (unbiased estimator) |
| PEFT | parameter-efficient fine-tuning; Hugging Face's library for LoRA |
| RFT | rejection-sampling fine-tuning; stage 2, fine-tuning on the model's own answers that the checker marked correct |
| RTX | NVIDIA's consumer GPU line (the laptop's RTX 4060, 8 GB) |
| SFT | supervised fine-tuning; stage 1, training on DeepSeek-R1 reasoning traces |
| vLLM | the inference engine used for sampling and evaluation |
| WSL | Windows Subsystem for Linux |
| WSL2 | Windows Subsystem for Linux, version 2 |
