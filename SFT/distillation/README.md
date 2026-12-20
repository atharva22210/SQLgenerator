# Teaching a model to generate SQL

Given a question, a schema and a reasoning budget, can a student learn to
write more accurate MySQL queries? We tested two different sources of
supervision. A larger model can supply probabilities for the next token.
A database can also check a student’s own answers, letting us train on
the ones that pass.

**For our 50M model, training directly on verified answers gave the best
measured result.** It solved 71 more held-out questions than supervised
fine-tuning (SFT) alone. A separate experiment with two Qwen models showed
that a larger teacher can transfer both the response format and SQL skills.
The two families have different sizes, initial training and tokenizers.
Compare each student with its own starting point.


## Experiment reports

1. [Cross-tokenizer distillation](01_cross_tokenizer_distillation/Takeaways.md) — Why did the first teacher break the student’s output format?
2. [Qwen distillation](02_qwen_distillation/Takeaways.md) — What changes when both models share a tokenizer?
3. [Off-policy self-distillation](03_off_policy_self_distillation/Takeaways.md) — Can the 50M student learn from its own verified SQL?
4. [On-policy self-distillation](04_on_policy_self_distillation/Takeaways.md) — Does a teacher with a simpler schema improve fresh student answers?
5. [Sequence-level distillation](05_sequence_level_distillation/Takeaways.md) — Can grouped rollouts and a frozen SFT reference preserve reasoning termination?

Each of the first four reports includes the figures and conclusions first. Expand its supporting
records for pilot settings, diagnostics, archived runs and limitations.

## Which checkpoint did each run start from?

Each arrow represents a separate training stage of about 2M student input
tokens. Follow arrows from left to right. Branches with the same parent
are independent. The percentages are final greedy SQL accuracy.

```mermaid
flowchart LR
    subgraph Native["Our 50M model"]
        S["After 8M supervised tokens<br/>61.06%"]
        S -->|Verified answers| CE["Cross-entropy<br/>63.38%"]
        S -->|Same verified answers| KL["Reference-conditioned KL<br/>57.46%"]
        S -->|Fresh answers| W["Pruned-schema KL<br/>60.31%"]
    end
    subgraph Qwen["Qwen 0.5B student with a frozen 7B teacher"]
        Q["Original Instruct<br/>68.96%"] -->|Fixed answers| F["Forward KL<br/>83.73%"]
        F -->|Fresh answers| A["Forward KL<br/>87.32%"]
        F -->|Fresh answers| B["Reverse KL<br/>87.32%"]
    end
```

## How to read the results

The main score counts correct results on **3,061 held-out questions**.
We generate one answer greedily, run its SQL and compare the result with
the reference on the same populated database. A different SQL string can
pass. Agreement on one database cannot prove equivalence on every database.
Format and reasoning length are scored separately.

- **Reasoning budget** controls the answer. Low, medium and high allow
  55, 79 and 512 reasoning tokens, respectively. These are upper limits. The main panel contains 1,343 low,
  973 medium and 745 high prompts. Zero skips reasoning and uses a separate
  set of 576 prompts. We never add it to the main score.
- **Training budget** counts student input tokens, including the prompt
  and answer. Only answer positions contribute to the loss. A 2M-token
  stage can finish well before a pass over the 39,755 training questions.
  [Coverage by run](04_on_policy_self_distillation/Takeaways.md#coveragetakeaways)
- **Off-policy** uses previously saved answers during optimization.
  **On-policy** samples answers from the current student as it changes.
  Either can use a KL loss to match a teacher’s next-token probabilities.
  Cross-entropy (CE) instead rewards the specific saved answer tokens.

## 1. Can the 50M student learn from its own answers?

All trained rows below start independently from the same 8M-token SFT
checkpoint and add about 2M input tokens. The first two trained rows use
the same verified answers in the same order. The last changes both the
teacher input and where answers come from.

| 50M checkpoint | Correct / 3,061 | Accuracy | Change vs SFT |
|---|---:|---:|---:|
| SFT baseline | 1,869 | 61.06% | — |
| [Fixed answers, reference-conditioned forward KL](03_off_policy_self_distillation/Takeaways.md#fixedforwardtakeaways) | 1,759 | 57.46% | −110 |
| [Fixed answers, verified CE](03_off_policy_self_distillation/Takeaways.md#fixedcrossentropytakeaways) | 1,940 | 63.38% | +71 |
| [Fresh answers, pruned-schema forward KL](04_on_policy_self_distillation/Takeaways.md#widetakeaways) | 1,846 | 60.31% | −23 |

The fixed pair answers a practical question. Given the same verified
responses, should we reward their tokens or imitate a frozen copy that sees
the reference SQL? Direct supervision won by **181 matches**. In the fresh
answer run, the student grew closer to its teacher on held-out prefixes
while losing accuracy. The teacher may have had too little advantage.
These single-seed results leave the model’s capacity ceiling open.

Start with the [verified dataset walkthrough](03_off_policy_self_distillation/Takeaways.md#readme)
for how retries become training examples. The [on-policy walkthrough](04_on_policy_self_distillation/Takeaways.md#readme)
explains how different prompts can share an answer prefix and why lower KL
can accompany worse SQL.

## 2. What changed with a larger Qwen teacher?

Here a frozen 7B model taught a 0.5B student with the same tokenizer.
Both continuation runs started from the **same** off-policy checkpoint.
Each received another 2M tokens. Neither continued from the other.

| Qwen student | Additional tokens since original | Correct / 3,061 | Accuracy | Change vs immediate parent |
|---|---:|---:|---:|---:|
| Original Instruct checkpoint | 0 | 2,111 | 68.96% | — |
| [Off-policy forward KL](02_qwen_distillation/Takeaways.md#fullforwardtakeaways) | 2M | 2,563 | 83.73% | +452 |
| [On-policy forward KL](02_qwen_distillation/Takeaways.md#fullforwardtakeaways) | 4M | 2,673 | 87.32% | +110 |
| [On-policy reverse KL](02_qwen_distillation/Takeaways.md#fullreversetakeaways) | 4M | 2,673 | 87.32% | +110 |

The two directions tied overall. Reverse KL solved six more low and twelve
more medium questions, while forward KL solved eighteen more high questions.
We lack an equal-budget second off-policy stage, so the extra 110 matches
cannot be attributed to fresh prefixes alone. [Run settings and raw results](02_qwen_distillation/Takeaways.md#fullseries)


## Notes on excluded runs and work in progress

- The [250K screen](04_on_policy_self_distillation/Takeaways.md#forwardkltakeaways)
  used a short schedule. Its 1,024-question limit carried into an
  [early 2M run](04_on_policy_self_distillation/Takeaways.md#fullforwardkltakeaways).
  That run repeated each question 10.75 times on average. The main 50M
  table uses the wider run, which visited 10,944 distinct questions.
- [Round two of verified training](03_off_policy_self_distillation/Takeaways.md#roundtwotakeaways)
  stopped during collection. The 63.38% result belongs to round one.
- The [earlier Qwen setup](02_qwen_distillation/Takeaways.md#takeaways) used a
  different prompt and sampler. Its development checks and the 250K pilots
  are separate from the full four-budget series.

The [cross-tokenizer failure](01_cross_tokenizer_distillation/Takeaways.md)
used a separate evaluation panel and is excluded from both comparisons.

<a id="rebuild-plots"></a>
<details>
<summary>Rebuild the figures and locate archived measurements</summary>

The numbered directories organize the reports. Their nested packages retain the original Python and Modal module names.

The plots use saved measurements. From the repository root, with Python
3.13 and Matplotlib 3.10.8 installed, run the following commands. They
write PNG files beside the relevant experiment reports and need no Modal,
GPU or W&B connection.

```bash
python SFT/distillation/plot_comparisons.py
python SFT/distillation/04_on_policy_self_distillation/plot_training.py
```

## Which measurements are in each plot?

[Full Qwen series](02_qwen_distillation/Takeaways.md#fullseries) and
[fixed 50M comparison](03_off_policy_self_distillation/Takeaways.md#readme) each include an
execution chart and a training chart. The [comparison script](plot_comparisons.py)
checks that the update sequence and final token count match the run summary.

The five CSV files are scalar extracts from the archived Modal volume
`sqlgen-sft-data`. Each row is one optimizer update. The horizontal axis
counts cumulative student input tokens since the start of that stage.
The vertical axis shows loss averaged over answer tokens in the update.
A trailing mean gives equal weight to ten consecutive updates, starting
at update ten. Use the raw trace for the earliest updates. The files
also preserve the gradient norm before clipping.

- The [fixed Qwen](02_qwen_distillation/results/qwen-common-teacher-off-policy-forward-2m-v1.csv),
  [fresh forward](02_qwen_distillation/results/qwen-common-teacher-on-policy-forward-2m-v1.csv)
  and [fresh reverse](02_qwen_distillation/results/qwen-common-teacher-on-policy-reverse-2m-v1.csv)
  files each have 242 rows. The original path is
  `sft/distillation/qwen_off_policy_forward_kl/<CSV stem>/train-summary.json`.
  The [full series JSON](02_qwen_distillation/results/full-series-results.json)
  supplies the checkpoint scores.
- [50M forward KL](03_off_policy_self_distillation/results/forward-kl.csv) and
  [50M cross-entropy](03_off_policy_self_distillation/results/cross-entropy.csv) each have 122
  rows from `sft/runs/fixed-plain-three-draw-2m-v1-<CSV stem>/summary.json`.
  Both runs used the same verified examples. The evaluation sources are
  the [KL comparison](03_off_policy_self_distillation/results/fixed-forward-full-comparison.json)
  and [CE comparison](03_off_policy_self_distillation/results/fixed-cross-entropy-results.json).

The [on-policy 50M script](04_on_policy_self_distillation/plot_training.py)
uses the local hint, continuation, optimizer, paired-result and fixed-prefix
JSON records. Its training curves use five-update smoothing. Its diagnostic
figures include the short screen and restricted-pool run so the effect of
repeating questions can be examined separately from the main comparison.

## Reading the charts

Accuracy bars are greedy evaluation endpoints. They cannot locate the
best update within a run. The main score divides the total low, medium
and high matches by 3,061. Zero has its own denominator of 576. Training
curves show how well each model fit its objective. The loss scales differ
between panels, and a lower value across different objectives does not
rank the resulting models.

</details>
