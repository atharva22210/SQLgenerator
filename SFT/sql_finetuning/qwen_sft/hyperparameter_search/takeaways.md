# SQL fine-tuning hyperparameter search

The lowest measured screening loss came from **Muon at 32,768 tokens per
update**, with a peak learning rate of **0.00424264**, companion AdamW peak of
**0.000424264**, and **zero Muon weight decay**. This is the recipe used for the
Qwen A/B/C comparison.

## Question and prediction

Which optimizer, learning rate, and batch size fit the SQL SFT workload
at equal token exposure? The search tested square-root learning-rate
scaling when changing batch size. No numerical loss or accuracy
prediction was recorded before the runs.

## Controlled settings

The search used the older tokenized SQL and abstention release and the same
pretrained initializer. It screened every configuration at **8,192,034
non-padding inputs** and measured assistant-token loss on the same eight
low-thinking SQL validation examples. The schedule used 3% warmup and
cosine decay over 32.768M tokens. The screen ended partway through that
schedule. Muon's companion AdamW retained 0.01 decay on its decayed parameter
groups in all Muon candidates.

## Measured results

| Candidate | What varied | Optimizer | Target batch tokens | Peak LR | Companion peak LR | Primary weight decay | Validation loss |
|---|---|---|---:|---:|---:|---:|---:|
| H1 | Learning rate | AdamW | 16,384 | 0.000020 | — | 0.01 | 1.06809 |
| H2 | Learning rate | AdamW | 16,384 | 0.000050 | — | 0.01 | 0.86505 |
| H3 | Learning rate | AdamW | 16,384 | 0.000100 | — | 0.01 | 0.76697 |
| H4 | Learning rate | AdamW | 16,384 | 0.000300 | — | 0.01 | 0.66927 |
| H5 | Learning rate | Muon | 16,384 | 0.000300 | 0.000300 | 0.01 | 0.85753 |
| H6 | Learning rate | Muon | 16,384 | 0.001000 | 0.000300 | 0.01 | 0.71152 |
| H7 | Learning rate | Muon | 16,384 | 0.003000 | 0.000300 | 0.01 | 0.65070 |
| H8 | Batch and scaled LR | AdamW | 8,192 | 0.000212 | — | 0.01 | 0.66603 |
| H9 | Batch and scaled LR | AdamW | 32,768 | 0.000424 | — | 0.01 | 0.68591 |
| H10 | Batch and scaled LR | Muon | 8,192 | 0.002121 | 0.000212 | 0.01 | 0.66582 |
| H11 | Batch and scaled LR | Muon | 32,768 | 0.004243 | 0.000424 | 0.01 | 0.64810 |
| H12 | Weight decay | AdamW | 32,768 | 0.000424 | — | 0 | 0.68557 |
| **H13** | **Weight decay** | **Muon** | **32,768** | **0.004243** | **0.000424** | **0** | **0.64756** |

![Validation loss at the screening endpoint for all thirteen candidates](screen_loss.svg)

Values are endpoint measurements from the saved console summaries. H1
resumed to the target budget, and its validation readback was logged at
the start of the remaining AdamW runs. [Screen results CSV](screen_results.csv) ·
[AdamW LR](https://modal.com/apps/ansh251/main/ap-89smKmGzrNehFa96DPhRB3) ·
[Muon LR](https://modal.com/apps/ansh251/main/ap-QXCp9iE4msSeNcZfVxUNS2) ·
[Batch size](https://modal.com/apps/ansh251/main/ap-qgMKjm57yoeNqN3ezwVACL) ·
[Weight decay](https://modal.com/apps/ansh251/main/ap-Z1dQcB1vRFJObuDGEdgfcJ)

### Budget check on the older data

The selected Muon run continued to 16,384,438 inputs. Its endpoint validation
loss fell from 0.64756 to 0.53582. MySQL scores were mixed on the same 50
development and 50 seen questions at each budget.

| Panel | Prompt | Result matches at 8.192M | At 16.384M | Gains | Regressions |
|---|---|---:|---:|---:|---:|
| Development | Zero | 17/50 | 21/50 | 8 | 4 |
| Development | High | 19/50 | 16/50 | 5 | 8 |
| Seen training | Zero | 25/50 | 30/50 | 8 | 3 |
| Seen training | High | 25/50 | 23/50 | 4 | 6 |

The earlier 8.192M checkpoint also matched 13 of 32 generations on the
eight-question checkpoint-selection diagnostic and 394 of 1,388 on
347 complete development questions prompted at all four budgets.
[16M training](https://modal.com/apps/ansh251/main/ap-kZzm3WoN5Fqeb7NDg3pqS1) ·
[Budget evaluation](https://modal.com/apps/ansh251/main/ap-BX3Ys2j2slcRJJvOdb8HSx) ·
[Eight-question diagnostic](https://modal.com/apps/ansh251/main/ap-xwuDvDpEhWKnp6WVJ6DFok) ·
[Development panel](https://modal.com/apps/ansh251/main/ap-b1WSkQOnv0ejDW7k1WU5P1)

## Explanation

The best Muon recipe scored lower than the best AdamW recipe on this
screen. Removing Muon decay changed the endpoint loss by just 0.00054
relative to the otherwise matched 32K run. We carried that recipe forward
and used a fresh full cosine schedule over 8M for the Qwen comparisons.
The older continuation's SQL results did not give a clear reason to double
the comparison budget.

## Limitations and next experiment

The search used one seed and a small loss panel. The 8M and 16M continuation
check shared a single optimizer trajectory, and its dataset differs from
the Qwen rewrite. Confirming any budget advantage on the refreshed Qwen data
would require a matched checkpoint comparison on the frozen MySQL panel.
