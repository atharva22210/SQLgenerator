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

For the training curves and evaluation breakdowns, see the
[50M fixed-answer comparison](self_distillation/README.md),
[50M fresh-answer run](on_policy_self_distillation/WideTakeaways.md)
and [Qwen stages](qwen_off_policy_forward_kl/FullSeries.md).
[Figure sources and reproduction](Figures.md) explains how to rebuild them offline.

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
  [Coverage by run](on_policy_self_distillation/CoverageTakeaways.md)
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
| [Fixed answers, reference-conditioned forward KL](self_distillation/FixedForwardTakeaways.md) | 1,759 | 57.46% | −110 |
| [Fixed answers, verified CE](self_distillation/FixedCrossEntropyTakeaways.md) | 1,940 | 63.38% | +71 |
| [Fresh answers, pruned-schema forward KL](on_policy_self_distillation/WideTakeaways.md) | 1,846 | 60.31% | −23 |

The fixed pair answers a practical question. Given the same verified
responses, should we reward their tokens or imitate a frozen copy that sees
the reference SQL? Direct supervision won by **181 matches**. In the fresh
answer run, the student grew closer to its teacher on held-out prefixes
while losing accuracy. The teacher may have had too little advantage.
These single-seed results leave the model’s capacity ceiling open.

Start with the [verified dataset walkthrough](self_distillation/README.md)
for how retries become training examples. The [on-policy walkthrough](on_policy_self_distillation/README.md)
explains how different prompts can share an answer prefix and why lower KL
can accompany worse SQL.

## 2. What changed with a larger Qwen teacher?

Here a frozen 7B model taught a 0.5B student with the same tokenizer.
Both continuation runs started from the **same** off-policy checkpoint.
Each received another 2M tokens. Neither continued from the other.

| Qwen student | Additional tokens since original | Correct / 3,061 | Accuracy | Change vs immediate parent |
|---|---:|---:|---:|---:|
| Original Instruct checkpoint | 0 | 2,111 | 68.96% | — |
| [Off-policy forward KL](qwen_off_policy_forward_kl/FullForwardTakeaways.md) | 2M | 2,563 | 83.73% | +452 |
| [On-policy forward KL](qwen_off_policy_forward_kl/FullForwardTakeaways.md) | 4M | 2,673 | 87.32% | +110 |
| [On-policy reverse KL](qwen_on_policy/FullReverseTakeaways.md) | 4M | 2,673 | 87.32% | +110 |

The two directions tied overall. Reverse KL solved six more low and twelve
more medium questions, while forward KL solved eighteen more high questions.
We lack an equal-budget second off-policy stage, so the extra 110 matches
cannot be attributed to fresh prefixes alone. [Run settings and raw results](qwen_off_policy_forward_kl/FullSeries.md)

### How teacher and student see the same answer

**Student** is Qwen2.5-Coder-0.5B-Instruct. **Teacher** is the frozen
Qwen2.5-Coder-7B-Instruct at revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`. Their downloaded tokenizer files
were byte-for-byte identical. Pin the student revision and verify vocabulary
IDs, output sizes, chat template, and EOS in the runner.

| Experiment | Who supplies the answer prefixes? | What loss do we use? |
|---|---|---|
| Off-policy forward KL | Fixed answers already in the training dataset | Forward KL, teacher to student |
| On-policy forward KL | Fresh rollouts from the current student | Same forward KL |
| On-policy reverse KL | Fresh rollouts from the current student | Reverse KL, student to teacher |

### One on-policy update

The Qwen 0.5B starting model is an **Instruct** checkpoint. The completed
off-policy training taught it our SQL answer format with only the ordinary
user message on the student side. Both full on-policy runs started
independently from the completed 2M off-policy checkpoint. The 250K
checkpoints and evaluations remain separate pilot records.

| Step | Student | Teacher |
|---|---|---|
| Generate a training answer | Sample a fresh answer from the current checkpoint given the question, schema, and requested budget | No generation |
| Score the answer at each position | Ordinary prompt plus the tokens the student already generated | [Fixed instruction and two examples](qwen_off_policy_forward_kl/teacher_prompt.py), then the same user message and the exact same student-generated answer tokens |
| Update | Compare next-token distributions and update the student | Frozen |

For example, if the student has produced `<budget>low</budget>` and a
newline, both models score what comes after that newline. The teacher can
favor opening `<think>` from that point. If the student instead opened
`<sql>` immediately, both models must score the actual prefix ending in
`<sql>`. No corrected prefix replaces it. The teacher's extra examples
change its chat context. They do not change which answer tokens we score.
Compare at the same response position even though that position has a
different index in the two chat sequences.

Use the same ordinary student prompt when collecting rollouts, training,
and evaluating. Keep malformed rollouts for the initial on-policy
comparison because they show the states the current student reaches. Mask
padding, score EOS if the student emits it, and record length-capped
rollouts without adding an artificial EOS. Sample again as the student
changes. Log the generating checkpoint, sampled-token and input-token
counts, format and length adherence, and truncation by budget.

### What each run tests

| Run | Prefixes | Loss | Main question |
|---|---|---|---|
| On-policy forward KL | Fresh answers from the current student | $D_{\mathrm{KL}}(\text{teacher}\parallel\text{student})$ | Does training on its own prefixes help it preserve the format and improve SQL or length? |
| On-policy reverse KL | Fresh answers from the current student | $D_{\mathrm{KL}}(\text{student}\parallel\text{teacher})$ | Does reversing the comparison improve the result under the same rollout rule? |

The two full on-policy runs matched initialization, prompt pools, four-budget
sampling, teacher context, optimizer, evaluation, and token budget. A
same-start, equal-budget fixed-prefix continuation would be needed to
isolate the effect of switching to fresh student-generated prefixes.

## Notes on excluded runs and work in progress

- The [250K screen](on_policy_self_distillation/ForwardKLTakeaways.md)
  used a short schedule. Its 1,024-question limit carried into an
  [early 2M run](on_policy_self_distillation/FullForwardKLTakeaways.md).
  That run repeated each question 10.75 times on average. The main 50M
  table uses the wider run, which visited 10,944 distinct questions.
- [Round two of verified training](self_distillation/RoundTwoTakeaways.md)
  stopped during collection. The 63.38% result belongs to round one.
- The [earlier Qwen setup](qwen_off_policy_forward_kl/Takeaways.md) used a
  different prompt and sampler. Its development checks and the 250K pilots
  are separate from the full four-budget series.

### Historical failure with different tokenizers

We used GOLD to compare Qwen 7B with our custom 50M model. After 2M training
tokens, the loss fell from 1.14 to 0.39, but SQL accuracy fell from about 56–59%
to 0% on a separate 576-question panel per budget (zero, low and high). The student closed its budget tag and then
repeated `>` instead of starting the next line.

Qwen has one token for `>\n`. Our student uses two tokens, `>` and a newline.
GOLD multiplies the student's probabilities for those two steps. That product
is a sensible score for the whole sequence. The problem is where GOLD uses it.
It stores the score under the student's newline token and compares it with
Qwen's standalone newline. Qwen's score for the whole `>\n` token is handled
separately by a loss that compares probability ranks. The same mismatch lets
Qwen's standalone `>` be compared with the student's second `>`, which
would produce `>>`.

The loss pushed down the correct newline logit on all 20 training examples we
checked. We reproduced the wrong prediction directly from the saved weights.
These checks identified a problem with the training signal. The exact sequence
of updates that made `>` dominate is still unknown. With a shared tokenizer,
we can compare predictions directly and study distillation without this merge.
See the [GOLD takeaway and worked example](off_policy_kd/Takeaways.md).
