# Distillation experiments

The Qwen model pair completed three full 2M-token runs. The custom 50M
student completed fixed-dataset forward KL and a matched cross-entropy
comparison. Pilot and historical records are separate from full results.

| Completed experiment | Result record |
|---|---|
| Historical GOLD run with the 50M student | [GOLD results and failure diagnosis](off_policy_kd/Takeaways.md) |
| Qwen off-policy forward KL and on-policy forward KL | [Full forward-KL results](qwen_off_policy_forward_kl/FullForwardTakeaways.md) |
| Qwen on-policy reverse KL | [Full reverse-KL results and Qwen comparison](qwen_on_policy/FullReverseTakeaways.md) |
| Fixed-dataset forward KL with our 50M student | [Full 50M KL results](self_distillation/FixedForwardTakeaways.md) |
| Fixed-dataset cross-entropy with our 50M student | [Full matched cross-entropy results](self_distillation/FixedCrossEntropyTakeaways.md) |

## Why we stopped using GOLD

We used GOLD to compare Qwen 7B with our custom 50M model. After 2M training
tokens, the loss fell from 1.14 to 0.39, but SQL accuracy fell from about 56–59%
to 0% across all three budgets. The student closed its budget tag and then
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

## Three experiments with Qwen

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

## On-policy forward and reverse KL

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

## Verified self-training with our 50M model

The [dataset plan](self_distillation/README.md) and
[fixed-run settings](self_distillation/FixedForwardKL.md) record how the
frozen SFT checkpoint generated the accepted dataset. Each training
prompt got up to three ordinary attempts. The verifier required a
matching SQL result, the expected response tags, and adherence to the
thinking limit.

We completed two matched 2M-token runs with the frozen dataset. The
forward KL run used a frozen copy of the student with reference SQL
in its prompt. The cross-entropy run used the saved response tokens as
targets and the ordinary student prompt. Cross-entropy improved over
the matched baseline, while this reference-conditioned KL run regressed
on the main panel. The
[50M on-policy self-distillation walkthrough](on_policy_self_distillation/README.md)
follows the hint pilots through forward KL training, held-out evaluation
and the wider 2M run. The 50M reverse KL variant remains untested.

## Evaluation and reporting

Use the [original 3,061-query SFT panel](../sql_finetuning/qwen_sft/execution/takeaways.md)
for the full comparisons, with 1,343 low, 973 medium, and 745 high questions.
Report the existing 576-question paired zero evaluation separately.
Preserve questions, fixtures, reference SQL, and scorer settings when
comparing checkpoints. The 128-prompt results are pilot records only.

The [full Qwen series](qwen_off_policy_forward_kl/FullSeries.md) records
checkpoint paths, exact counts, timings, and links to the pilot records.
The [50M fixed-run record](self_distillation/FixedForwardKL.md) links the
data and full evaluations for both 50M objectives.
