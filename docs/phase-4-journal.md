# Phase 4 journal: GRPO with a verifiable reward

Chronological, as the other phase journals: what was decided and built, in order, with the reasons
given at the time. The plan is `docs/phase-4-plan.md`; the pre-registration EXP-010g, EXP-010h,
EXP-012, EXP-013, EXP-014a-c in `experiments.md`.

## 1. Context on 19-20 Oct: the size question before the code

Phase 3 closed on 19 Oct with RFT beating SFT by +3.3 GSM8K / +5.8 MATH-500 in the trained format
(three seeds, a token-matched control), the pass@k ceiling untouched, and a quarter of SFT
generations looping. Phase 4's start checkpoint followed from the plan's decision 6: `rft` seed 0.

The budget did not follow. PLAN.md's Phase 4 (64 prompts x 8 samples per step, 500 steps, five runs
of that size) priced at the rates the 18-19 Oct session had measured came to about 90 H100-hours,
INR 34,000, because the trained model writes 1,400-2,600 tokens per completion where the base wrote
150-900, and RL sampling is the dominant cost. The user's reaction was the right one ("are you
kidding me"), and the plan was not changed until they had chosen: three shapes were priced (as
planned, INR 34,000; half size with every run kept, INR 6,500 for the runs; minimal with two runs,
INR 2,700). Asked what the half-size shape buys over the minimal one, the answer was the seed repeat
(without it no ablation difference is readable) and the KL and loss-normalisation ablations (the
design questions the interview story needs). The user chose the half-size shape, B: 32 prompts x 8,
1,536-token cap, 200 steps, main + seed + three ablations, in two node sessions.

At the same time the user set rules for the node session from what they had watched on 18-19 Oct:
compare two methods on the same subset, pinned; reduce a subset only while the CI stays usable; check
hyperparameters and subsets before every launch; use the whole GPU (all sets in one process);
background watchers poll under two minutes; no idle gaps. These became section 7 of the plan, section 3
of the handoff, and the preflight script. The pre-registration was written and committed (cc0caa1)
before any code, with one honest note in EXP-014b: at one optimiser step per generation the PPO clip
never activates, so the DAPO ablation tests dynamic sampling and the clip-higher setting is inert.

The notebook had been deleted by the user on 19 Oct (the disk cost INR 112 a day), so both sessions
start from the Hub. With the rebuilds, the debugging run, the evals and the two Phase 3 ablations the
honest Phase 4 total is about 26 node-hours, INR 9,800, not the INR 6,500 of the runs alone; the plan
says so and leaves the ceiling to the user.

## 2. What was built (20 Oct, laptop, no GPU)

- **`rlvr-grpo` (`src/rlvr/train/grpo.py`).** A wrapper around TRL 1.15's `GRPOTrainer` in the shape
  of `rlvr-sft`: YAML config with `--set` overrides and the same numeric-string cast, the prompt set
  rebuilt from the learnable-prompt file with the shared think-tag template and checked against the
  committed manifest's `learnable_hash` (count and hash; a mismatch refuses to run), the GSM8K slice
  drawn by seed, and `run_info.json` with the prompt hash and the prompt ids used. The reward is one
  function with three parts logged separately: finished (the last token is EOS or the completion is
  under the cap), format (one closed think block, one answer block, the eval harness's own check),
  correct (the harness's extraction and math-verify grading); reward 1 only when all three hold. The
  per-call statistics (reward, the three rates, format-only rate, mean and p90 length, "Wait" counts,
  repeated-answer groups, zero-variance groups) go to `reward_log.jsonl` and, through TRL's
  `log_metric` hook, to W&B; a `hacking_flags` function reads PLAN.md step 6's signals off the log
  at the end (length growth without accuracy, format-only outputs, repeated answers, Wait-spam,
  rising truncation) and writes the verdict into `run_info.json`.
- **TRL's names, mapped.** Reading `GRPOConfig` in the installed TRL: `loss_type='grpo'` is the
  published per-sequence normalisation (the main run), `'dr_grpo'` the constant normalisation,
  `'dapo'` the token-level one, and TRL's *default* is `dapo`, so the main run sets `grpo`
  explicitly; `scale_rewards='group'` divides by the group std, `'none'` does not; `epsilon_high`
  is DAPO's clip-higher; `num_iterations=1` with one optimiser step per generation keeps the run
  on-policy (ratio 1, clip inert, `clip_ratio` logged to show it). Dynamic sampling is not in TRL
  (the word appears once, in a comment), so it is a subclass: over-generate `oversample` x the
  prompts, score them all through TRL's own path, keep the first 32 groups whose advantages are not
  all zero, fill from the front when there are fewer, and subselect every tensor of the returned
  batch by row. The optimiser step therefore sees the same number of completions in every run; the
  extra cost is sampling and scoring, and the informative fraction is logged per step.
- **The dev evaluation every 50 steps** is not inside the trainer. TRL's own `eval_strategy`
  samples completions on the eval prompts at the training temperature, which is a sampled reward,
  not the greedy dev accuracy the LR rule and the curve want. Instead the trainer saves weights-only
  checkpoints every 50 steps (`save_only_model`; about 7 GB each in fp32) and the session script runs
  `rlvr-eval` on each with the dev config, one process per checkpoint, 3 minutes each. Same
  evidence, no second engine inside the training process, the GPU doing one thing at a time.
- **Memory arithmetic for the H100:** fp32 master weights 6.8 GB, gradients 6.8, Adam 13.6, the
  frozen reference in bf16 3.4, vLLM at 35 % of the card 28 GB for the KV cache, activations with
  gradient checkpointing a few GB at a 32-completion micro-batch: about 60 GB. The debugging run
  measures it; `RLVR_GRPO_EXTRA` lowers the vLLM fraction if it must.
- **`rlvr-build-rft --keep-incorrect`** (EXP-010g: the correctness filter off, every other filter on;
  `meta.correct` recorded per example, `fraction_incorrect` in the manifest) and
  **`--per-problem-select random --select-seed N`** (EXP-010h: two usable samples drawn at random per
  problem with a per-problem seed, instead of the shortest two). Tests on hand-built samples for
  both, including that the random draw never picks an incorrect sample when the filter is on.
- **`scripts/phase4_preflight.py`.** Prints the resolved config and refuses a launch that differs
  from the plan's row for the named run (every shape-B knob and the one the ablation changes,
  including the output directory, so an ablation cannot overwrite the main run's folder), that uses a
  prompt file whose hash or count differs from the manifest, or that starts from a checkpoint whose
  `run_info.json` is not the RFT run at commit bb6f2a6; `--subsets` reproduces the pinned
  300-problem subsets through the harness and compares the hashes. A test loads the committed
  config with each row's overrides and asserts every row passes and a wrong knob is named.
- **`scripts/phase4_rental.sh`.** `setup` (Hub downloads, the data rebuilt and its hashes asserted
  against the committed manifest, the `rft` dev baseline, the subset check), `smoke`, `p3ablations`,
  `debug` (prints seconds per step and the 200-step projection), `main`, `seed`, `a1`-`a3` (each:
  preflight, train, the dev evals of its checkpoints), `evals` (all sets of a checkpoint in one
  process), `report`; `session1` and `session2` chain them. Every ablation is a `--set` override of
  the one config file, so the row in the preflight table is the single source of what each run is.
- **`scripts/grpo_correctness_check.py`** (PLAN.md step 1). Builds a small `GRPOTrainer` (HF
  generate, LoRA, Qwen3-0.6B-Base, 8 prompts x 4 samples, 256 tokens) and, for each generation batch
  TRL produces, recomputes with `src/rlvr/ref`: the group advantages from the re-scored rewards
  against TRL's `advantages`; the policy's per-token log-probs with a plain forward pass and the
  loss with `grpo_loss` against TRL's `_compute_loss` on the same tensors; the k3 KL against TRL's
  logged `kl`. Three settings: the main run's, A3's (Dr. GRPO), A1's (no KL). One constant differs
  by construction: Dr. GRPO divides by B x max_completion_length in TRL and by B x T_padded in the
  reference; the script rescales and says so. The check runs on the laptop's GPU from the user's
  terminal (the Claude Code shell cannot hold a multi-minute GPU job here); its table goes into this
  journal and the engineering notes before any node time.
- **The handoff rewritten for Phase 4** (`docs/e2e-session-handoff.md`): state, the user's laptop
  steps, the session-1 table with estimates and the measurement step, the seven rules with the exact
  tmux and watcher commands, the rates behind the estimates, the archive and Delete routine, session 2,
  the opening message.

Tests: 21 new (config, prompt set and manifest, the reward's three parts and the cap edge cases, the
statistics and the hacking flags, the group selection of dynamic sampling, the TRL config for shape B
and the ablations, the preflight against the committed config, the two builder options). Not done on
the laptop: the correctness check itself (the user's terminal, about 15 minutes with the model
download), and the node smoke of `rlvr-grpo` with vLLM colocated, which is the first GPU step of
session 1.

## 3. The correctness check, four runs to get it right (20 Oct, the user's terminal)

PLAN.md Phase 4 step 1 asks for the own reference loop to be checked against the library before
any node time. The check went through four runs on the laptop's 8 GB GPU, each exposing something.

1. **Out of memory** in the check's own forward pass: 32 completions through the 0.6B model at
   once with full-vocabulary logits is about 10 GB. TRL had generated and scored the batch fine.
   Fix: both sides of the comparison run four sequences at a time.
2. **`current_gradient_accumulation_steps` missing**: TRL's `_compute_loss` divides every
   micro-batch loss by a counter that only the Trainer loop sets. The chunked check sets it to 1,
   so each chunk returns its own mean and the average over equal chunks is the batch value.
3. **A check with no teeth.** Loss values and KL matched TRL to ten decimals, and the dynamic
   table showed zero informative groups, because the real reward was 0 for every completion: the
   base 0.6B never writes a finished, well-formed, correct think-tag answer in 256 tokens. With all
   advantages zero the policy term is never exercised, and at ratio 1 the published GRPO loss
   *value* is exactly 0 for any centred advantages, so a matching value proves little. Fix: TRL
   trains on a deterministic mixed reward in the check (the last hex digit of the completion's
   SHA-1; the real reward's rate is still reported), and the check compares the *gradients* of
   TRL's loss and of the reference loss with respect to the LoRA weights on the same batch.
4. **The run that counts** (Qwen3-0.6B-Base, LoRA r 16, 8 prompts x 4 samples, 256 tokens, bf16,
   HF generate, three generation batches per setting):

| setting | step | real reward rate | zero-adv groups | mean reward | adv max diff | ref loss | TRL loss | loss diff | grad cosine | grad max diff | grad rel diff | ref KL | TRL KL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main (grpo, group std, beta 0.04) | 0 | 0.000 | 0.12 | 0.500 | 2.97e-04 | 0.000038 | 0.000038 | 1.40e-09 | 0.999914 | 2.15e-03 | 1.31e-02 | 0.000873 | 0.000870 |
| main | 1 | 0.000 | 0.00 | 0.438 | 2.97e-04 | 0.000004 | 0.000004 | 9.31e-09 | 0.999903 | 1.46e-03 | 1.39e-02 | 0.000119 | 0.000094 |
| main | 2 | 0.000 | 0.00 | 0.562 | 2.97e-04 | 0.000035 | 0.000035 | 3.73e-09 | 0.999903 | 1.32e-03 | 1.39e-02 | 0.000847 | 0.000854 |
| A3 (dr_grpo, no scaling) | 0 | 0.000 | 0.12 | 0.500 | 0.00e+00 | -0.022495 | -0.022495 | 1.04e-09 | 0.999917 | 6.25e-04 | 1.29e-02 | 0.000873 | 0.000870 |
| A3 | 1 | 0.000 | 0.00 | 0.438 | 0.00e+00 | -0.027035 | -0.027035 | 3.35e-10 | 0.999902 | 1.24e-03 | 1.40e-02 | 0.000119 | 0.000094 |
| A3 | 2 | 0.000 | 0.00 | 0.562 | 0.00e+00 | 0.018490 | 0.018490 | 2.68e-09 | 0.999907 | 5.10e-04 | 1.36e-02 | 0.000847 | 0.000854 |
| A1 (beta 0) | 0 | 0.000 | 0.12 | 0.500 | 2.97e-04 | 0.000000 | 0.000000 | 1.86e-09 | 0.999920 | 2.15e-03 | 1.27e-02 | - | - |
| A1 | 1 | 0.000 | 0.00 | 0.438 | 2.97e-04 | 0.000000 | 0.000000 | 3.73e-09 | 0.999907 | 1.58e-03 | 1.36e-02 | - | - |
| A1 | 2 | 0.000 | 0.00 | 0.562 | 2.97e-04 | 0.000000 | 0.000000 | 3.73e-09 | 0.999880 | 1.71e-03 | 1.55e-02 | - | - |

| dynamic sampling (oversample 2) | step | rows returned / expected | shapes consistent | groups generated | informative | filled | kept zero-advantage |
|---|---|---|---|---|---|---|---|
| | 0 | 32 / 32 | True | 16 | 16 | 0 | 0 |
| | 1 | 32 / 32 | True | 16 | 15 | 0 | 0 |
| | 2 | 32 / 32 | True | 16 | 15 | 0 | 0 |

Reading. The loss values agree to 1e-9 in every setting, including Dr. GRPO's constant
normalisation (after the one rescaling the script documents: TRL divides by B x
max_completion_length, the reference by B x T_padded). The advantages agree exactly without std
scaling and to 3e-4 with it: TRL adds 1e-4 to the group std, the reference 1e-6, a convention and
not an error; the reference's default stays, the difference is stated here. The KL (k3) agrees
with TRL's logged value to 2e-5 (TRL's log is a per-micro-batch average in bf16). The gradients
with respect to the LoRA weights have cosine 0.9999 and a relative norm difference of 1.3-1.6 % in
every setting, the same in the KL-free setting, which points at bf16 forward noise between two
log-softmax paths rather than at a term that one side has and the other lacks (a missing term
would show up as a setting-dependent gap). A `--dtype float32` option was added to confirm this; if
the fp32 run brings the relative difference under 1e-3 the check is closed. The dynamic-sampling
subclass returns exactly the planned number of rows with every tensor subselected alike, and with a
mixed reward 15-16 of the 16 over-generated groups are informative, so the selection path works
where the earlier all-zero run could not show it. The real reward's rate was 0 on this model and
cap, as expected; the real reward is covered by the CPU unit tests (finished, format, correct, the
cap edge cases) and will first fire on the node's smoke with the RFT checkpoint.

**The fp32 confirmation (20 Oct, two more runs).** The first fp32 attempt made the gap *larger*
(loss diff 1e-5, gradient relative difference 5-11 %), because `--dtype float32` had changed only
the weights: TRL's forward still ran under bf16 autocast (`bf16=True` in the trainer config) while
the reference forward ran in fp32, two precisions compared against each other. With autocast off
for the fp32 check (59b5e1e), on 4 prompts x 4 samples at 192 tokens, chunk 1:

| setting | step | adv max diff | loss diff | grad cosine | grad max diff | grad rel diff |
|---|---|---|---|---|---|---|
| main, fp32 | 0 | 2.97e-04 (the 1e-4 vs 1e-6 std epsilon) | 7.45e-09 | 1.000000 | 1.66e-05 | 1.44e-05 |
| main, fp32 | 1 | 1.48e-04 | 3.73e-09 | 1.000000 | 9.58e-06 | 1.28e-05 |

The gradients agree to 1.4e-5 in relative norm: the 1.3 % of the bf16 run was bf16 forward noise,
as suspected, and the reference loss and TRL's are the same function of the same inputs. One more
thing the fp32 run shows: its KL is exactly 0, because no optimiser step is taken between the
generation batches and the policy *is* the reference. The bf16 run's KL of 8e-4 was therefore
numerical noise between two forwards of the same weights, matched on both sides because both read
the same noise through the same k3 formula; the KL term's arithmetic is checked, a KL from an
actual policy drift is not, and the k3 unit tests in `tests/test_ref_advantages_kl.py` are what
cover that. The check is closed; PLAN.md Phase 4 step 1 is done.

## 4. The ceiling (20 Oct, after the check closed)

The user raised the ceiling to INR 22,000 (USD 262) in one line, after the recap that put Phase 4 at
shape B at about INR 9,800 on top of the INR 11,450 spent. Written into the plan's section 5, PLAN.md
section 11, COMPUTE.md and the handoff's section 0. Headroom over the estimate is about INR 700,
under two H100-hours, so the plan's drop order and the ten-minute rule are the only answers to a
failed run; a rerun is a question for the user. With that, everything on the laptop side of the
handoff is done and the next step is the notebook.

## 5. Session 1 on the node (20-21 Oct) and the laptop fold-in (21 Oct)

**Before the node started (20 Oct, laptop).** Three things came up in the hour before the notebook
was created, all from the user's questions. The user merged PR #4 (phase-3-rft, which carried
phase-2-sft) into main; the tags `phase-2` and `phase-3` were added and the README rows updated, and
the Phase 4 branch needs no rebase since its base commit is in main. The user asked whether to Stop
or Delete between the sessions: at INR 112 a day for the disk against INR 285 and 45 minutes for a
path B rebuild, Stop wins for any gap under about 2.5 days, so the handoff and the plan were changed
to Stop after session 1 and Delete after session 2 (4339c36). And the user asked what the `EXIT=`
line the chaining relies on was, which found a bug: the session script printed its own
`EXIT=0 step=<run>` after training and before the dev evals of the checkpoints, so a watcher on
`^EXIT=` would have launched the next step on top of the evals, the GPU collision the rules forbid.
The script now prints no `EXIT=` line and the handoff's watcher reads only the log's last line,
anchored (a8b9f69); the user relayed the anchored watcher to the node in chat and pulled the fix
between `setup` and `smoke`, so every run of record is on the fixed commit.

Two practical lessons from starting Claude Code on the node: `--dangerously-skip-permissions` is
refused for root, and the 18 Oct session's transcript shows it ran in `auto` permission mode, so
that is what session 1 used (`claude --permission-mode auto`). And the GitHub token is typed once at
the clone and once more for a mid-session pull; nothing stores it.

**The session, in order (UTC, 20 Oct; the node's session log and notes are in the archive).**
12:14 tmux started; 12:24 path B build launched with the model download in parallel. The build
stalled: uv sat on the torch and triton downloads with the cache size flat, three times, because
the PyTorch index serves triton from a host this node reached at under 1 MB/s with multi-minute
stalls; the node fetched the two wheels with `curl -C -`, checked them against the index's sha256,
installed them `--no-deps`, and the fourth attempt took 2.5 minutes. First GPU job at 13:52, 88
minutes after billing began (INR 555 of idle against INR 160 planned). `setup` 14 min with two
relaunches (the RFT builder rewrote the tracked Phase 3 data report's date line and the harness
refused the dirty tree; torchcodec had come back through the extras install), every hash equal to
the committed manifests. `smoke` 2 min. The two Phase 3 ablations 53 min (EXP-010g's set turned out
only 6.9 % incorrect: the shortest two finished traces of a problem are mostly correct ones). The
debugging run hit CUDA OOM twice at the plan's micro-batch of 32 (first with 11 GiB of fragmentation,
then with the expandable-segments allocator and vLLM at 0.30: 76.7 GiB allocated, so the need was
real: 32 completions of about 1,700 tokens over a 151,936-token vocabulary in fp32 is about 33 GB of
logits on top of 58 GB of weights, optimiser, reference and vLLM). The agent stopped and asked as rule
3 required; the user decided at 15:23 UTC: micro-batch 16, gradient accumulation 16, vLLM 0.30,
expandable segments, for every run alike, with one fallback to 8 allowed without asking. The debugging
run then measured 54.1 s per step (3.3 h projected for 200 steps against the plan's 3.8), the main run
launched at 16:13 and finished at 19:31 (56.3 s per step), the seed run 19:32 to 22:50 (56.2 s), the
evals 22:51 to 23:47 (the n = 32 sampling 28 min against 43 estimated), the uploads 8.5 minutes in
three parallel streams, the archive at 00:00 UTC (188 MB, 875 files). The user, back at about 00:15
UTC, asked the agent for a fast-restart recipe for session 2; the agent uploaded the three wheels to
the Hub with a hash file, wrote the recipe as section 11 of the hand-back, and, since the archive was
already built, uploaded the final hand-back, log and notes as a separate 26 KB addendum. Stop at
01:30 UTC (07:00 IST). The user was away from 15:30 UTC; the agent wrote its own decision policy for
failures before anything happened (ten-minute rule, one OOM fallback, relaunch once on a non-OOM
crash, no new steps, never Stop) and nothing in it was needed.

**The fold-in (21 Oct, laptop).** The user downloaded the archive and sent the agent's closing
screenshot; the first extraction and reading went on the main archive, then the user said a second
file with the setup steps "changed the hash": the main archive's hash was unchanged, the new material
was the addendum on the Hub, fetched into its own folder. The paired tables are the `report` step's
job on the node, but the `rft` eval folders were not on the new disk (they live in the Phase 3
archive), so the laptop computed them from the per-sample files of the two archives with the same
`compare_checkpoints.py`: ten comparisons (grpo vs rft on three templates and vs sft, seed 1 vs
main and vs rft, the two Phase 3 ablations vs rft, and the n = 32 pass@k tables). The last two needed
the `rft` and `sft` n = 32 sample files, which the Phase 3 archive does not carry (only their
metrics), so they were fetched from the Hub dataset. Two tooling notes for the record: Git Bash's
MSYS path conversion mangles `/mnt/c/...` arguments and shell variables inside a `wsl -- bash -lc`
string, so WSL work goes through script files run with `MSYS_NO_PATHCONV=1`; and the pass@k plot
script draws one series per eval set, so a figure with three sample runs merges them (the committed
figure is the GRPO run alone, with the paired tables carrying the comparison). A new
`scripts/plot_grpo_curves.py` draws the per-step statistics and the dev curves of the two runs.

The node's three patches were applied (`git apply`): micro-batch 16 and vLLM 0.30 in the config,
pinned by the preflight (the code defaults too, which a unit test caught); `setup_env.sh`
pre-installs torch and triton wheels found under the wheels folder, removes torchcodec after the
extras step and fails its verify if it is back. The three suggestions were done too: the RFT builder
writes its report and figure next to the data; the session script excludes `controls/` (13 GB) from
the RFT download; and the hacking watch's repeated-answer flag now needs repeated *incorrect*
answers, because the plain rate rose with accuracy and flagged both healthy runs (the test suite
covers the new statistic and the fallback for older logs). Committed as fb856a8 with the tables and
figures; the report, registry, ledger, plan and the session 2 handoff followed.

**What session 1 settled (the report has the tables).** GRPO beat `rft` on every set with 500 or more
problems, paired, in the trained format (+4.1 GSM8K, +4.8 perturbed, +7.0 MATH-500, +7.0 Countdown),
and the gain is mostly termination: truncation fell from 15 to 5 % and 40 to 21 %, the other
templates did not move except zero-shot GSM8K, and the pass@k curves say sharpening on GSM8K with a
small persistent gain on MATH-500 (+1.9 at k = 16), the same shape RFT had. The seed repeat
reproduced the GSM8K-family and Countdown gains to within a point and landed 4.8 points lower on
MATH-500, so that gain is positive in both seeds with its size unresolved and the ablations will be
read against a 4.8-point noise row there. Two hypotheses were wrong and are written as such: Countdown
doubled instead of staying put (termination transferred to the one task where nothing finished), and
the seed difference on MATH-500 exceeded 3 points. One pre-registered rule was under-specified (the
format clause of the method falsifier does not say whether truncated completions count) and is read
by its intent with the literal number beside it. EXP-010g has no power by construction and says so.

## 6. "How do you know it is termination?" (21 Oct, the user's question)

The first recap said GRPO beat RFT "mostly by learning to finish". The user asked how that was
known and not assumed. It was an inference from four correlations (truncation fell where accuracy
rose, the other templates did not move, Countdown's gain tracked its truncation, the finished rate
rose in training), and one of the same curves pointed the other way (the correct rate among
finished completions rose from 0.52 to 0.79). The per-sample files allow a direct answer, so the
answer was computed rather than argued: `scripts/decompose_gain.py` splits the paired gain per
problem by whether the reference completion finished, with bootstrap CIs. The whole net gain sits on
problems `rft` truncated (+4.2 of +4.1 on GSM8K, +10.2 of +7.0 on MATH-500, +11.2 of +7.0 on
Countdown); among problems both runs finished the paired accuracy difference is +1.1 [-0.6, 2.8] and
0.0 [-4.3, 3.9]; seed 1 and the zero-shot template decompose consistently; Phase 3's RFT step shows
the same shape against `sft`. With the Phase 3 cap experiment (the truncated generations loop at
8,192 tokens too) this is as close to "GRPO learnt to stop looping and nothing else measurable at
greedy" as the data allow, with the caveat written in report section 4.5 that truncation is an
outcome of the policy, so the split is descriptive, not a fixed-strata causal estimate. The report,
the registry and the README now say the measured thing instead of "mostly".

## 7. The cap run, and the chain of questions (21 Oct)

Asked whether GRPO worked, the answer was: as a method yes (stable, verified, falsifier not fired),
as a reasoning improvement mostly no (the gain is termination, no transfer outside the trained
format, no gain at level 4, the reward plateaued by step 50, a third of the compute on
zero-variance groups). Asked whether the original plan's shape (64 x 8, 2,048 cap, 400-600 steps)
would have done better, the answer was: not the steps (the curves say they were idle) and not the
prompt count, but the cap might, because the p90 length sat at the 1,536 cap throughout training
and a quarter of completions were cut and scored 0, so the reward may have selected for brevity over
solving. The targeted test is one run at 2,048 with everything else the same, about 4.3 h plus the
n = 32 sampling, which either costs INR 1,700 more or A3's slot. The user chose A3's slot: EXP-015
is pre-registered (both-finished paired difference and pass@16 as the headline reads, with the
falsifier that the cap is not what limits the reasoning gain), the session script, preflight,
sample config, tests, plan, handoff and report are updated, and A3 is deferred with its
pre-registration standing.

One correction made while writing this: the previous recap and the report's section 4.1 quoted the
base model's zero-shot MATH-500 as 63.2; that is `sft`'s zero-shot number (Phase 2). The base's is
53.8 (Phase 1), so the pipeline adds 11 points on MATH-500 under the best prompt, not 1, and the
claim that it "mostly repaired a format it broke" holds for GSM8K's trained-format row, not for
MATH-500. The report says so where the number appears.

The user's rule, now in plan section 9: no run goes into a session table without its link in the
new `docs/research-narrative.md`, one section per phase with what was known, the intuition, the
question, the prediction and falsifier, the id, what the run said and what it raised. The file was
written for Phases 0 to 4 from the reports and the registry, and its last table is session 2.

## 8. Session 2 on the node, the fold-in, and the Delete (21 Oct 2026)

**Before the restart (morning, laptop).** The user asked for the exact steps from Start to the
hand-over; the reply was handoff section 1 (Start; `HF_TOKEN` and `WANDB_API_KEY` exported and copied
into tmux's global environment; the pull with the read-only GitHub token to 8e94fb5; the torch / vLLM /
flash-attn import line; the torchcodec assert; `triton_check.py`; `claude --permission-mode auto` in a
tmux session) and the section 7 opening message.

**Session 2 on the node (03:25 to about 16:52 UTC).** From the hand-back (S2.1-S2.13) and log rows
49-91:
- 03:30 `setup` skipped everything on disk and re-checked the data and subset hashes (10 s).
- 03:31 `a1` launched. The ten-minute watcher waited on `train_log.jsonl`, which the trainer writes
  once at the end; the projection was computed at 04:28 from the stdout log (0.90x). The user asked
  mid-run whether micro-batch 24 would fit: not a valid value (256 must be a multiple), and 32 had
  not fit on 20 Oct. a1 ran 40.3 s/step because TRL skips the reference model at beta 0; no KL logged.
- 05:55 `a2` chained within a minute; 85.3 s/step (64 groups generated, 32 kept); the user asked for a
  mid-run health check at step 97. 10:50 `cap` chained; 71.8 s/step against the 73 projected; no OOM
  at micro-batch 16. 15:00 `evals` (59 min), 16:00 `report` (under a minute; the compares against
  `rft` skipped, its folders absent). 16:01-16:14 the three ablation finals uploaded by hand (the
  step lacked them). 16:17 hand-back, 16:18 archive (1,774 paths) and its hash on the Hub, 16:19 the
  addendum.
- 16:22-16:25 the user asked for the verification commands in a text file, then the Windows versions.
- 16:33 the laptop session's request, relayed by the user: the offline KL of a1, main and cap
  against `rft` on their logged completions, and a zero-shot eval of the a1 final. 16:35-16:43: the
  eval (4.4 min), the KL script twice (the first run's bootstrap CI was degenerate, one generator per
  resample; fixed and rerun, the first output kept). 16:46 S2.13 and the second addendum. About 15
  minutes, INR 95.
- The user Deleted the notebook about 16:52 UTC after both addenda's hashes checked on the laptop.

**While session 2 ran (laptop).** The user asked, from an interviewer's view, whether the phases
read as a chain of questions or as a recipe run; the answer (the skeleton is the recipe, the
questions inside each phase came from the previous phase's numbers, two runs were added and one
displaced by observations, the failed predictions are the proof) led to the README rewrite
(b039541: the question first, the decomposition table, how the question arose, what every number
carries) and a resume draft outside the repo. The user then asked about reward hacking: the watch
is on every run, nothing fired that survived a second look, and the project's structural biases are
the cap plus the finished-only reward (tested by EXP-015), the loss normalisations (A3, deferred),
verifier gaming (checked in the code: tag stuffing, hedged answers and post-answer babble all score
0), reasoning collapse (not measured; the completion lengths say it did not happen) and memorisation
(the gap and the probe).

**The fold-in (afternoon and evening, laptop).** Archive and addenda fetched from the Hub, hashes
checked; the compares of a1, a2 and cap against `rft` and the decompositions (a1 against main and
`rft`, a2 and cap against `rft`) computed; the four-run curves and the cap pass@k figure plotted;
the node's compare tables, the cap decomposition, the a1 zero-shot compare and the KL json copied in.
Found on the way: the GRPO model card the node pushed to the Hub was SFT-shaped (`push_to_hub.py`
had one card template); a GRPO branch with a test was added and `cards/grpo.md` regenerated from the
archive; the Hub copy waits for the user's token. The node's seven changes were applied (handoff
rule 5, the config comment, the session script's uploads; the rest recorded). Report sections 10-18,
the registry closes, the narrative's session 2 section and the "Open now" table for the next phases
(EXP-016 to 019, EXP-010i), the ledger, these notes, the engineering notes, the README's result lines,
the PR body and `docs/phase-5-plan.md` written and committed.

**What changed in the picture.** Session 1 left two readings; session 2 closed one. The cap, the
reference penalty and the batch composition each change how much stopping the policy learns and
nothing else that the evals can see; outside the trained format no on-policy stage after SFT has
moved the number. The open question is now whether the prompts were the limit (EXP-018), and the
cheapest way to buy stopping (EXP-016, EXP-019). The budget is spent to within about INR 250, so
the free tests go first.

<!-- short-forms-key: generated, everything above this line is unchanged -->

---

## Key to short forms

Added 30 Nov 2026 as a reading aid; nothing above this section was changed. Terms are defined in [`GLOSSARY.md`](../GLOSSARY.md), experiments in [`experiments.md`](../experiments.md), and claim IDs in [`outputs/reports/evidence/`](../outputs/reports/evidence/README.md).

**IDs used in this document**

| short form | what it refers to |
|---|---|
| EXP-010g | Experiment, phase 4, Phase 3 ablation: RFT without the correctness filter: selection or self-distillation? (status: done: inconclusive by construction). Entry in `experiments.md`. |
| EXP-010h | Experiment, phase 4, Phase 3 ablation: Random-two instead of shortest-two: how much of RFT's stopping effect is length selection? (status: done). Entry in `experiments.md`. |
| EXP-010i | Experiment, phase 3 debt: Matched-incorrect rejection-sampling set: the powered version of EXP-010g (status: not run). Entry in `experiments.md`. |
| EXP-012 | Experiment, phase 4: GRPO from `rft` against `rft`, paired: does RL beat selection, and is it sharpening or capability? (status: done: falsifier did not fire). Entry in `experiments.md`. |
| EXP-013 | Experiment, phase 4: Seed repeat of the main GRPO run: the noise row (status: done: MATH-500 hypothesis failed). Entry in `experiments.md`. |
| EXP-014a | Experiment, phase 4: Ablation A1: KL beta 0.04 versus 0 (status: done: hypothesis failed in sign). Entry in `experiments.md`. |
| EXP-014b | Experiment, phase 4: Ablation A2: dynamic sampling (and clip-higher) (status: done: falsifier fired). Entry in `experiments.md`. |
| EXP-015 | Experiment, phase 4: The 1,536-token cap: is the missing reasoning gain an artefact of the reward's length pressure? (status: done: falsifier fired). Entry in `experiments.md`. |
| EXP-016 | Experiment, phase 5: Budget forcing on the SFT and RFT checkpoints: does a decoding rule recover the termination gain? (status: done: hypothesis held on three of four clauses, falsifier did not fire). Entry in `experiments.md`. |
| EXP-018 | Experiment, phase 5: GRPO on a harder prompt pool (MATH levels 3-5): is the termination-only result about the prompts? (status: not run). Entry in `experiments.md`. |
| EXP-019 | Experiment, phase 5: DPO on finished-correct versus looping pairs: the cheapest teacher of termination (status: dropped). Entry in `experiments.md`. |
| A1 | Phase 4 ablation A1: GRPO with the KL penalty off (beta 0.04 against 0). EXP-014a. |
| A3 | Phase 4 ablation A3: the Dr. GRPO loss normalisation. EXP-014c, deferred (never run). |
| S2.1 | Step 1 of the hand-back list from session 2 on the H100 node (Phase 4). |
| S2.13 | Step 13 of the hand-back list from session 2 on the H100 node (Phase 4). |

**Abbreviations used in this document**

| short form | stands for |
|---|---|
| bf16 | bfloat16, the 16-bit number format used in training and decoding |
| CI | confidence interval (95 % paired bootstrap unless stated); in `ci_local.sh` and "CI checks", continuous integration |
| CUDA | NVIDIA's GPU programming platform |
| DAPO | Decoupled Clip and Dynamic sAmpling Policy Optimization (source of clip-higher and dynamic sampling) |
| Dr. GRPO | "GRPO done right": a variant that changes how the loss is normalised over tokens |
| EOS | end-of-sequence token |
| fp32 | 32-bit floating point |
| GRPO | Group Relative Policy Optimization; stage 3, RL with a correct/incorrect reward |
| GSM8K | Grade School Math 8K benchmark |
| H100 | NVIDIA H100 data-centre GPU (80 GB) |
| HF | Hugging Face |
| INR | Indian rupees |
| IST | India Standard Time (UTC + 5:30) |
| KL | Kullback-Leibler divergence; here the penalty that keeps the policy close to the reference model |
| KV | key-value (the attention cache) |
| LoRA | low-rank adaptation (trains small added matrices instead of all weights) |
| LR | learning rate |
| MATH-500 | the 500-problem subset of the MATH test split |
| MSYS | the Unix layer under Git Bash on Windows |
| OOM | out of memory |
| pass@k | probability that at least one of k samples is right (unbiased estimator) |
| PPO | Proximal Policy Optimization |
| PR | pull request |
| RFT | rejection-sampling fine-tuning; stage 2, fine-tuning on the model's own answers that the checker marked correct |
| RL | reinforcement learning |
| SFT | supervised fine-tuning; stage 1, training on DeepSeek-R1 reasoning traces |
| TRL | Hugging Face's Transformer Reinforcement Learning library (the GRPO trainer) |
| USD | US dollars |
| UTC | Coordinated Universal Time |
| vLLM | the inference engine used for sampling and evaluation |
| W&B | Weights & Biases (experiment tracking) |
| WSL | Windows Subsystem for Linux |
| YAML | a configuration file format |
