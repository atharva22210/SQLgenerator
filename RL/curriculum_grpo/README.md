# Can easier SQL questions help GRPO learn from harder ones?

**[Read the results and next research question](Takeaways.md)** · [Shop SQL transfer analysis](Takeaways.md#which-parts-of-shop-sql-differ-from-gretel)

**Verifier change.** The [fresh cycle](https://modal.com/apps/rl-exp/main/ap-EsVL7oy8pNYmdvg25Aiict) uses the ordering fix in `5262d9c`. Keep the [stopped run](Takeaways.md) separate. Scores from the original verifier are historical context only until both panels have been scored under the same rules.

Our model sometimes generates eight wrong answers to the same question. With eight identical rewards, GRPO cannot tell which answer to encourage. In the [previous cycle](../full_cycle/Takeaways.md), 427 of 1,000 held-out question and budget pairs still had zero successes in eight attempts at update 96.

Suppose a question needs both a join and an aggregation. Learning those operations separately might help the model produce one correct combined query later. That one success among seven failures gives GRPO a comparison it can learn from. The curriculum tests whether delaying harder questions helps this happen. It could also backfire if the model reaches a final pass full of questions it still cannot solve.

## What changes across the four passes?

Start with frozen SFT-1. For each of 1,481 training questions, sample eight answers at the Low thinking budget and score their execution. Use the number correct to rank questions. A score of zero means we saw no success in eight tries. It does not establish that a question is impossible.

Each question has four training visits, one per thinking budget. A pass contains 1,481 visits, so an easier question can appear twice under different budgets while a harder one waits. Each pass has 23 updates of 64 visits and one of nine. Shuffle within a pass so batches contain a mix of difficulties.

| Pass | Updates | Easiest quarter | Second | Third | Hardest quarter |
|---|---|---:|---:|---:|---:|
| 1 | 1–24 | 50% | 50% | 0% | 0% |
| 2 | 25–48 | 30% | 30% | 30% | 10% |
| 3 | 49–72 | 15% | 15% | 35% | 35% |
| 4 | 73–96 | 5% | 5% | 35% | 55% |

These are planned shares of visits, rounded to whole examples. Each column adds to one pass. For each budget, rank the remaining questions and fill the four bands according to their remaining slots. For example, after pass 1 the easiest band has half its original slots left. Ties are shuffled with a fixed seed. The bands can change membership as scores change. They are relative ranks, so the hardest band need not consist entirely of zero scores.

After each pass the CPU averages the complete groups from that pass for each visited question. If a question got 2/8 and 4/8 under two budgets, its new score is 3/8. Keep the previous estimate for questions with no complete group. Use the pool median for an unresolved initial profile. This needs no extra generations. Different budgets and changes in model weights within a pass make these estimates noisy. Pass 4 takes all remaining pairs. We preserve all 5,924 distinct pairs and balance budgets across passes.

## What would count as improvement?

Compare against the [adaptive baseline](../full_cycle/Takeaways.md) on the same 250 held-out questions under all four budgets. Validation never sets the order.

- **Primary measure.** Among pairs where SFT-1 scored 0/8, compare how many reach at least one success at update 96 in each run. Count gains and losses on the same cases and report unresolved exclusions. Check their average success rate too. A lucky sample can move a case from zero to one.
- **Overall accuracy.** Compare sampled Pass@1, Pass@8 and greedy accuracy against 36.13%, 57.3% and 45.5%. Check whether previously solved cases regress. Four budgets share a question, so treat the question as the unit of uncertainty.
- **Training signal.** For questions that scored zero during profiling, count mixed groups on their first training visit and track the mix each pass. A higher training reward alone could just mean easier batches.

Use eight fresh temperature-1 answers for every training visit, no top-ups. Keep AdamW, peak learning rate 1e-5, two warmup updates, KL weight 0.01, clipping threshold 0.2 and seed 42. The baseline used 8–16 answers. This comparison tests the combined recipe. Isolating order would require a shuffled fixed-eight run.

## Run and recover

Use the repository's local Python environment with Modal configured for the project workspace. The shared [A10 runtime](../infrastructure_selection/part_b_rl_profiling/exp_1f_colocated_rl/gpu.py) and CPU MySQL verifier supply remote dependencies. From the repository root run

```sh
.venv/bin/modal run --detach -m RL.curriculum_grpo.run
```

Expect 11,848 profiling and 47,392 training generations. The completed cycle took 84.5 A10 worker minutes including validation. The launcher limit is two hours. Save greedy validation and separate full checkpoints at updates 24, 48, 72 and 96. Run full sampled validation at 96. Intermediate weights support later sampling without retraining.

The Modal volume `sqlgen-sft-data` stores each run under `/rl_experiments/grpo-curriculum/<run-id>/`. Resume an interrupted run with the same command and `--run-id <run-id>` after the old worker stops. Keep the profile, schedules, rollouts and checkpoints together. Use a fresh ID for a new experiment.

[MTSQL-R1, section 3.3.1](https://arxiv.org/pdf/2510.12831) motivates ranking by observed SQL success. [A Step Harder](https://arxiv.org/abs/2610.13669) motivates revisiting difficulty as the policy changes. The percentages and CPU update rule are our experimental choices.

## Rebuild the dashboards

The [takeaways](Takeaways.md) explain the completed comparison. The intermediate panels were generated separately using the saved weights. Only if they are missing, run `.venv/bin/modal run --detach -m RL.curriculum_grpo.evaluate --run-id 20261230-215828-curriculum`. This uses an A10 for inference.

From the repository root, download the saved evidence, recheck affected answers with the CPU verifier and build the offline reports. The recheck needs the project Modal workspace. It preserves the original reward files.

```sh
run=20261230-215828-curriculum
folder=artifacts/rl/curriculum_grpo/$run
.venv/bin/python -m RL.curriculum_grpo.download "$run"
.venv/bin/modal run -m RL.curriculum_grpo.rescore --folder "$folder"
.venv/bin/python -m RL.curriculum_grpo.report "$folder"
.venv/bin/python -m RL.curriculum_grpo.explorer "$folder"
```

In `explore.html`, choose **Baseline** to overlay the original and curriculum runs. Greedy has five checkpoints. The checkbox excludes the six questions affected by the verifier change. Pass@1 and Pass@8 show only the two measured original endpoints with no interpolation.

Use the other tabs to filter by source and budget, click a transition cell and inspect case IDs. Select any two checkpoints to audit gains and losses. The export buttons save the filtered counts as CSV.

Open `curriculum.html` for the checkpoint comparison, `dashboard/dashboard.html` for training curves and `validation.html` for greedy accuracy and budget adherence. The same folder contains `accuracy.csv`, `comparison.json`, the original run metrics and TensorBoard events. The CSV reports fractions from zero to one. Keep raw responses and private run data in the ignored artifacts folder.

The historical SFT-1 and adaptive panels come from `grpo-full-cycle/20261230-115445-dynamic16`. The recheck uses stored tokens for the six validation questions affected by the ordering fix and any unresolved answers. The aggregate comparison resamples whole questions 10,000 times to keep their four budgets together. Historical greedy outputs lack tokens, so we exclude the affected questions from both sides of that comparison.
