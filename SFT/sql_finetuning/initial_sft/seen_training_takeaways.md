# SQL generation on previously seen training questions

The model matched 25 of 50 seen questions at both zero and high thinking. Seeing a question during training did not guarantee a correct generated query.

## Question

Does the selected checkpoint answer questions it consumed during SFT more accurately than the held-out questions?

## Prediction

Seen questions may be easier; the amount of improvement and the ranking by thinking budget were unknown.

## Controlled settings

| Setting | Value |
| --- | --- |
| Checkpoint | Same selected Muon 32K screen checkpoint |
| Selection | 50 unique consumed training question IDs; uniform sample; seed 42 |
| Instructions | Zero and high; seeing a question does not mean both variants were trained |
| Decoding | Greedy; 1,536 new tokens maximum |
| Scoring | Same MySQL comparator and original reasoning caps as the development diagnostic |

## Measured results

| Budget | Runnable | Correct | Length adherent |
| --- | ---: | ---: | ---: |
| Zero | 43/50 | 25/50 | 49/50 |
| High | 41/50 | 25/50 | 48/50 |

Both passed on 18 questions and both missed on 18. Seven passed only at zero and seven only at high.

## Explanation

The sampled training questions had higher fixture accuracy at both budgets than the 347-question held-out panel. Even on seen questions, half the generations at each budget missed. Higher thinking changed individual answers in both directions.

## Limitations

The panels differ in domain and case mix; the observed difference cannot isolate memorization. The sample is small, and each reference result comes from one fixture. Token-level training loss measures a different quantity from whole-query correctness.

## Next experiment

Use common answerable SQL and paired abstention cases when comparing the A, B and C mixtures. Include chat evaluation to measure the intended benefit of C.

[Generation](https://modal.com/apps/ansh251/main/ap-T8C83zObhPalIYxxTqWR37) and [MySQL scoring](https://modal.com/apps/ansh251/main/ap-IiEKBkGULXvafTZw2EfMu8).
