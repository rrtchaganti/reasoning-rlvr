# Phase 5 plan: the cost of termination, and whether the prompts were the limit

Written 21 Oct 2026 after Phase 4 session 2, from `docs/research-narrative.md` "Open now (after
session 2)". **Status: option A chosen by the user on 21 Oct 2026 and run 21-22 Oct (EXP-016, EXP-017 done,
`outputs/reports/phase-5.md`, merged as PR #6, tag `phase-5`). Options B to D were not taken (the
user's budget decision, 22 Oct 2026); the plan from here is `docs/plan-after-phase-4.md`.** Nothing here runs before (a) the user
picks a budget option in section 4 and (b) the Phase 4 PR is merged. Every run has its narrative link
and its `experiments.md` entry (EXP-016 to EXP-019, EXP-010i, EXP-014c); the rules of
`docs/phase-4-plan.md` section 7 and section 9 item 3 carry over.

## 0. What Phase 4 left

In the trained format every post-SFT gain is termination; a longer cap, no KL penalty and a
better-filled batch each buy more or less of the same stopping and nothing on the problems both
policies finish; no on-policy stage after SFT moved the best-prompt accuracy beyond noise
(`outputs/reports/phase-4.md` section 18). Two questions follow, in order of cost:

1. **How cheaply can stopping be bought?** If a decoding rule or an off-policy pair buys what RFT and
   GRPO bought, the three GPU-hours of GRPO were the expensive way to a format fix.
2. **Were the prompts the limit?** The pool was MATH levels 1-3 plus GSM8K; the eval gains sit on
   levels 1-3; a third to a half of the training groups were all-correct; the reward plateaued by
   step 50.

PLAN.md's Phase 5 (DPO) and Phase 6 (test-time compute) are re-cut around these two questions; Phase
7 (distillation, serving) stays an engineering deliverable, last or cut.

## 1. The runs, free ones first

| order | run | id | where | cost | what it decides |
|---|---|---|---|---|---|
| 1 | budget forcing on `sft` and `rft`: force `</think>\n<answer>` at a budget B, let the model finish | EXP-016 | laptop (4060, bf16, greedy; Phase 1 ran the 1.7B evals there) | INR 0, about 6 GPU-hours of laptop time | whether the training taught what a rule provides |
| 2 | accuracy against generated tokens: greedy, maj@k and pass@k per checkpoint from the existing n = 32 / 64 sample sets | EXP-017 | laptop, no GPU | INR 0 | whether the RL policy is the cheapest way to its own number |
| 3 | matched-incorrect rejection-sampling set (the powered EXP-010g) | EXP-010i | H100, inside the next session | about 0.5 h, INR 300 | whether the correctness filter is RFT's mechanism |
| 4 | DPO on finished-correct vs looping pairs from the EXP-009 samples of `sft` | EXP-019 | H100 | about 1.5 h, INR 800 | whether an off-policy pair buys the termination gain |
| 5 | GRPO on MATH levels 3-5 with `rft` solve rate in (0, 0.5] | EXP-018 | H100 | about 4.5 h, INR 1,700 | whether the prompts were the limit |
| 6 | Dr. GRPO normalisation (deferred from Phase 4) | EXP-014c | H100 | about 3.5 h, INR 1,400 | whether the normalisation's length bias is visible here |

Runs 1 and 2 go first because their answers change whether 3-6 are worth renting for: if a decoding
rule recovers most of the gain and voting over `rft` matches `grpo` greedy, the case for more RL at
this scale is weak and run 5 is the only one left with a question.

## 2. What has to be built (laptop, with tests, before any run)

- `rlvr-eval --force-stop-at B`: the sampler stops at B tokens if no `</think>` has been emitted,
  appends the closing tags, continues for up to 128 tokens; the per-sample file records whether the
  stop was forced. Unit test on a fake sampler; a smoke on the 0.6B base.
- `scripts/plot_accuracy_vs_tokens.py`: one chart per set, accuracy with CIs against mean generated
  tokens per problem, series per checkpoint (greedy, maj@k, pass@k), from sample files; test on a
  synthetic sample set.
- `rlvr-build-dpo`: pairs from the EXP-009 sample files (chosen: the shortest finished correct trace;
  rejected: a truncated trace of the same prompt), manifest with hash; `rlvr-dpo` over TRL's
  `DPOTrainer` with the project's run_info and preflight row. Tests on a toy sample file.
- `rlvr-build-rft --match-incorrect 0.5`: the matched-incorrect kept set; test.
- The level 3-5 prompt pool: a solve-rate pass of `rft` on MATH-train levels 3-5 (n = 8, T = 1.0,
  on the node, about 40 min, INR 250, inside EXP-018's cost) and a new manifest; `phase4_preflight.py`
  rows for `hard`, `dpo`, `a3`.
- `scripts/phase5_rental.sh` with the Phase 4 script's shape (resumable steps, anchored EXIT lines,
  preflight first, report step with the paired tables and the uploads); the handoff rewritten for
  path B (the Hub wheels, no disk).
- Carry-over fixes: `rlvr-grpo` appends `train_log.jsonl` per step; `kl_offline.py` into `scripts/`
  with a CPU test on a toy model; a per-set truncation column in the card.

About two laptop days.

## 3. Eval protocol

As Phase 4: five-set greedy think-tag evals in one process, paired against `sft`, `rft` and `grpo` on
shared ids with bootstrap CIs, the noise row 0.3 / 0.2 / 4.8 / 0.6, the decomposition for every
trained checkpoint, the pinned subsets for pass@k, the perturbation gap and the probe for any
checkpoint trained on new prompts (EXP-018). Zero-shot for every trained checkpoint, since the Phase 4
lesson is that the trained-format number and the best-prompt number disagree.

## 4. Budget options (the user's decision; rate INR 379.05 per H100 node-hour, setup from the Hub wheels about 0.3 h)

| option | runs | node-hours | rupees | new ceiling (project at about INR 21,750 now) |
|---|---|---|---|---|
| A | 1, 2 only | 0 | 0 | none needed |
| B | A + 3 + 4 in one session | about 2.5 | about INR 950 | INR 23,000 |
| C | B + 5 | about 7 | about INR 2,650 | INR 24,500 |
| D | C + 6 | about 10.5 | about INR 4,000 | INR 26,000 |

A single session for B, C or D (no Stop between runs; the node is Deleted at the end as in Phase 4).
Recommendation: **A now, then decide B or C on A's results**; D only if the Phase 4 debts are to be
closed for the write-up. The drop order inside a session: EXP-014c, then EXP-010i, then EXP-019; EXP-018
is never dropped once started.

## 5. What would change this plan

- EXP-016 recovering most of the gain: run 4 (DPO) loses its point (a free rule beats a cheap
  trainer); run 5 keeps its question.
- EXP-017 showing `rft` maj@4 at or above `grpo` greedy on MATH-500: the write-up's test-time-compute
  chart is the headline of Phase 5, and a verifier for best-of-N becomes the natural next ask.
- EXP-018 moving the both-finished difference: the project's central claim gets its first exception
  and the next question is scale of the pool, not the method.

## 6. Rules carried over (unchanged)

Narrative link and registry entry before any run; preflight before every run; same subsets across
methods; whole GPU per process; watchers under two minutes on the stdout logs; no idle gaps; the node
agent never Stops or Deletes; secrets only as environment variables; the harness refuses a dirty tree;
every deviation written where its number is quoted; the ledger row before the number is believed.

<!-- short-forms-key: generated, everything above this line is unchanged -->

---

## Key to short forms

Added 30 Nov 2026 as a reading aid; nothing above this section was changed. Terms are defined in [`GLOSSARY.md`](../GLOSSARY.md), experiments in [`experiments.md`](../experiments.md), and claim IDs in [`outputs/reports/evidence/`](../outputs/reports/evidence/README.md).

**IDs used in this document**

| short form | what it refers to |
|---|---|
| EXP-009 | Experiment, phase 3: Solve-rate distribution of the SFT policy on its training prompts (status: done: sampled at a 2,048 cap, see deviation). Entry in `experiments.md`. |
| EXP-010g | Experiment, phase 4, Phase 3 ablation: RFT without the correctness filter: selection or self-distillation? (status: done: inconclusive by construction). Entry in `experiments.md`. |
| EXP-010i | Experiment, phase 3 debt: Matched-incorrect rejection-sampling set: the powered version of EXP-010g (status: not run). Entry in `experiments.md`. |
| EXP-014c | Experiment, phase 4: Ablation A3: Dr. GRPO loss normalisation (status: deferred). Entry in `experiments.md`. |
| EXP-016 | Experiment, phase 5: Budget forcing on the SFT and RFT checkpoints: does a decoding rule recover the termination gain? (status: done: hypothesis held on three of four clauses, falsifier did not fire). Entry in `experiments.md`. |
| EXP-017 | Experiment, phase 5: Accuracy against generated tokens: majority vote and pass@k from the existing sample sets (status: done: hypothesis held, falsifier did not fire). Entry in `experiments.md`. |
| EXP-018 | Experiment, phase 5: GRPO on a harder prompt pool (MATH levels 3-5): is the termination-only result about the prompts? (status: not run). Entry in `experiments.md`. |
| EXP-019 | Experiment, phase 5: DPO on finished-correct versus looping pairs: the cheapest teacher of termination (status: dropped). Entry in `experiments.md`. |

**Abbreviations used in this document**

| short form | stands for |
|---|---|
| best-of-N | pick the highest-scoring of N samples by a verifier |
| bf16 | bfloat16, the 16-bit number format used in training and decoding |
| DPO | Direct Preference Optimization |
| Dr. GRPO | "GRPO done right": a variant that changes how the loss is normalised over tokens |
| GRPO | Group Relative Policy Optimization; stage 3, RL with a correct/incorrect reward |
| GSM8K | Grade School Math 8K benchmark |
| H100 | NVIDIA H100 data-centre GPU (80 GB) |
| INR | Indian rupees |
| KL | Kullback-Leibler divergence; here the penalty that keeps the policy close to the reference model |
| maj@k | majority vote over k samples |
| MATH-500 | the 500-problem subset of the MATH test split |
| pass@k | probability that at least one of k samples is right (unbiased estimator) |
| PR | pull request |
| RFT | rejection-sampling fine-tuning; stage 2, fine-tuning on the model's own answers that the checker marked correct |
| RL | reinforcement learning |
| SFT | supervised fine-tuning; stage 1, training on DeepSeek-R1 reasoning traces |
| TRL | Hugging Face's Transformer Reinforcement Learning library (the GRPO trainer) |
