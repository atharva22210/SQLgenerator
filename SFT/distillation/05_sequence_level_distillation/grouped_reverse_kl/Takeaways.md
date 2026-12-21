# Type D — Grouped reverse distillation with an SFT reference

**Greedy SQL execution accuracy fell from 61.06% to 56.48% on the same 3,061 questions.**
After 250,978 additional tokens, the student solved 140 fewer questions, a decline of
4.57 percentage points. Questions whose reference used `GROUP BY` accounted for
101 of those 140 net losses.

The strongest clue came from changing only the reasoning supplied to the trained
model. On 34 of 38 selected failures, it produced a correct query when given the
original SFT reasoning. **The reasoning prefix affected the result. What made
training change that prefix remains unconfirmed.**

## Question and prediction

Could the 50M student learn from Qwen while retaining the ability to finish its
reasoning and produce correct SQL? [Earlier training](../sequence_level/Takeaways.md)
had reduced the probability of closing the reasoning block. We expected that
comparing four responses per question and anchoring the student to its original
supervised fine-tuning (SFT) checkpoint would help preserve that behavior.
A strong anchor could also restrict improvement.

## Controlled settings

The student started from the [8M-token SFT checkpoint](../../03_off_policy_self_distillation/Takeaways.md).
Each update used two prompts and four fresh student responses per prompt.
Frozen Qwen scored each completed response. We subtracted the current student's
log probability, calibrated the score by reasoning budget and compared the four
scores within each prompt. The student also received a truncation penalty and a
separate KL penalty against frozen SFT with β = 0.02. MySQL execution did not
enter the training objective. See the [recipe](README.md) and [scoring code](../grouped_reverse/rollouts.py).

The [pilot](https://modal.com/apps/ansh251/main/ap-GYjwJ1QlyeMj5cdw6DGHbX)
completed 25 updates per variant. The no-KL control stopped at 40,008 tokens.
The KL run resumed at 39,907 and [finished](https://modal.com/apps/ansh251/main/ap-ASVb4i6aQ2it7lLsvlhhco)
at update 179. The count includes the prompt for each rollout and the generated
tokens. We kept seed 42, a 1,536-token response cap, AdamW, peak learning rate
2e-5, gradient norm cap 1, 60K warmup and a 2M schedule horizon. Only the KL
variant reached 250K, so the comparison measures the whole recipe against SFT.

## Measured results

### 1. Where did we lose accuracy?

The [main evaluation](https://modal.com/apps/ansh251/main/ap-8H1GdHWXvXzG6frmtqzMm4)
compared greedy queries against the same reference results on populated MySQL
fixtures. A loss is a previously correct answer that became wrong. A gain is the reverse.

| Requested reasoning | Cases | Original SFT | Type D | Lost | Gained | Change |
|---|---:|---:|---:|---:|---:|---:|
| Low | 1,343 | 967 (72.00%) | 885 (65.90%) | 183 | 101 | −6.11 pp |
| Medium | 973 | 566 (58.17%) | 521 (53.55%) | 141 | 96 | −4.62 pp |
| High | 745 | 336 (45.10%) | 323 (43.36%) | 110 | 97 | −1.74 pp |
| **Main** | **3,061** | **1,869 (61.06%)** | **1,729 (56.48%)** | **434** | **294** | **−4.57 pp** |
| Zero, separate | 576 | 324 (56.25%) | 333 (57.81%) | 56 | 65 | +1.56 pp |

Changes use unrounded counts. Low accounted for 82 of the 140 net losses.

**Why another report shows 57.81% as the baseline.** The [first evaluation](Screen250kTakeaways.md#frozen-panel-evaluation)
used a different panel of 1,728 SQL cases across zero, low and high. There, SFT
scored 999/1,728 (57.81%) and Type D scored 934/1,728 (54.05%). SQL truncations
fell from 16 to 2. The separate missing-context check fell from 564/600 to 0/600
on the explicit abstention proxy. Those 600 cases contribute nothing to the
3,061-question SQL decline.

### 2. Did SQL stop running, or did it run and return the wrong answer?

**Confirmed. Most of the net decline came from runnable queries.** Among pairs
that ran both times, 320 answers broke and 192 recovered, a net loss of 128.
Transitions involving execution failures or rejected queries cost another 12
(114 lost, 102 gained). Overall, runnable queries actually rose from 2,540 to 2,568.

| Reference SQL | Cases | SFT correct | Type D correct | Net loss |
|---|---:|---:|---:|---:|
| Outer GROUP BY | 1,108 | 700 (63.18%) | 599 (54.06%) | 101 |
| No outer GROUP BY | 1,953 | 1,169 (59.86%) | 1,130 (57.86%) | 39 |

For example, a count per state became one total for all states. In other cases
removing an unnecessary breakdown fixed the answer. Among runnable flips,
dropping grouping cost 85 answers where the reference grouped and recovered
20 where it did not. The 101 above counts **all** net losses on grouped questions,
including filter and column errors. [All 512 runnable changes](SQLRegressionTakeaways.md)

### 3. Why did zero improve while thinking declined?

**Confirmed on 576 matched questions.** Each appeared twice with the same question,
schema and fixture. Only the budget instruction changed. Each source had one
assigned thinking budget, with 192 each at low, medium and high.

| Mode | SFT → Type D correct | Net from execution failures and recoveries | Net among runnable pairs |
|---|---:|---:|---:|
| Zero | 324 → 333 | +23 | −14 |
| Thinking | 324 → 302 | +2 | −24 |

Both modes lost accuracy among queries that ran at both checkpoints. Zero
recovered enough execution failures to offset that loss. The zero gain is
specific to this panel. [Matched comparison](PairedBudgetTakeaways.md)

### 4. Was the problem in the reasoning or in generating SQL from it?

We selected 40 questions where both modes originally passed and only thinking
became wrong. We gave each checkpoint both saved reasoning prefixes, cutting
at the closing thinking tag before any SQL. Two questions changed correctness
on same-model replay, leaving 38 stable failures.

| Reasoning supplied | SFT generates SQL | Type D generates SQL |
|---|---:|---:|
| Original SFT | 38/38 | **34/38** |
| Type D | 15/38 | 0/38 |

**Confirmed on these selected failures.** With the trained SQL generator fixed,
changing the reasoning restored 34 answers. On 21 cases only changing the
reasoning helped, on 13 either swap worked, on two only changing the SQL
generator helped, and on two neither single change worked. Requiring identical
SQL on both self-replays still gave 33/37 recoveries. The diagonal results
follow from case selection. These rates do not estimate recovery across the
whole benchmark. [Trace swap and 14 comparison cases](TraceSwapTakeaways.md)

## Explanation

### 5. What changed inside the 34 reasoning traces?

In the [case-by-case review](TraceReview.csv), the trained plan lost a filter
in 11 cases, grouping in seven, an output or calculation in three and a schema
mapping in one. Six introduced a wrong operation or restriction, four used a
wrong column and two were ambiguous. Each case has one primary label.

For source 37038, the question asked for production in Russia in 2019. The
trained trace repeated 2019 in its recap but specified only the country when
planning the filter. Its SQL omitted the year. With the original trace, the
same trained decoder included both conditions. **Repeating a requirement did
not guarantee that the model would apply it.**

**Length as the cause remains unconfirmed.** Original reasoning was longer
on 33/38 stable failures. Yet low had the smallest median reduction (40 → 34
tokens) and the largest accuracy loss. Medium went from 68 → 45 and high from
89 → 69. With identical SQL, shorter thinking won 106/194 training comparisons.
The swap changed content, wording and length together. [Length audit](LengthTakeaways.md)

### 6. Did the reward encourage these changes?

**Confirmed in training.** Of 1,364 SQL draws, 720 received a positive advantage.
Of those, 360 failed MySQL correctness. Four wrong answers still produced a
positive advantage for at least one draw on 119/121 such prompts. At update 56,
the correct sum by genre earned +0.716, two incorrect global sums each earned
+0.150, and the remaining answer earned −1.017. The unusually poor fourth
answer pulled the mean below both global sums.

The reward also ranked correct answers higher in 370/490 within-question
comparisons. Positive counts do not measure the direction or size of the
combined parameter update. [Execution audit](SQLRegressionTakeaways.md#training-reward)

**Confirmed in retrospective scoring.** With the same SFT SQL ending attached
to both traces, Qwen alone preferred the later trace in 12/34 cases. Subtracting
the original student's log probability reversed nine more preferences. The
later trace won 21/34 at initialization, 14/34 at 100,263 tokens and 8/34 at
250,978 tokens. On source 37038, Qwen scored the later response 6.81 nats
lower, but the initial student scored it 10.57 lower. The difference favored
the incomplete plan by about 3.75 nats. [Reward comparison](TraceRewardTakeaways.md)

**Unconfirmed.** We have not shown that relative weighting caused the regression.
These reconstructed pairs were never a sampled training group. The changing
preference also argues against a persistent reward bias toward incomplete plans.

## Limitations and decision

Keep original SFT as the baseline. This is one seed with no matched 250K no-KL
control. We cannot attribute the decline to the KL coefficient, tokenizer
mismatch or any single loss term. Fixture agreement can accept an incomplete
query. The original reasoning was sometimes flawed even when its query passed.
The [run record](Screen250kTakeaways.md) preserves checkpoint and evaluation IDs.

## Next experiment

Test **one change** from the same SFT start. Compute the existing four-response
advantages first, then replace a positive advantage with zero when the SQL
fails MySQL verification. Keep negative advantages, the reference KL penalty,
the truncation rule and non-SQL handling unchanged. Filtering before normalization
would erase the group signal on 53/341 prompts with exactly one correct draw.
The proposed rule changes the objective and removes the zero-mean guarantee.

Hold the teacher, rollout count, optimizer, schedule and 250K token budget fixed.
Compare against this run on the same 3,061 cases, then inspect grouped questions
and matched zero/thinking results. This intervention is **untested**. It cannot
detect an incomplete explanation followed by a query that passes the fixture.
