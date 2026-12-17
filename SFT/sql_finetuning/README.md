# SQL fine-tuning: experiment guide

We train our own 48,564,432-parameter model to produce SQL from a question and
schema. **Qwen2.5-Coder-7B-Instruct writes training answers; Qwen itself is not
fine-tuned in these experiments.** Unless a report says otherwise, each training
comparison starts from the same pretrained weights with a fresh optimizer.

## What each experiment means

| Step | Question | What we ran | Main observation | Record |
| --- | --- | --- | --- | --- |
| Training smoke | Does the training path work? | Two AdamW updates on a small pool | Finite losses and successful updates; no accuracy claim | [Smoke](initial_sft/training_smoke_takeaways.md) |
| Optimizer search | Which optimizer, learning rate, batch and decay should we use? | AdamW/Muon screens on the earlier SFT dataset | Muon 32K with zero hidden decay had the lowest measured eight-example screening loss | [Search](initial_sft/search_takeaways.md) |
| Early generation diagnostics | Does a low token loss mean correct SQL? | Small held-out/seen panels and a longer-training comparison | More reasoning or more training did not consistently improve SQL | [Early diagnostics](initial_sft/README.md) |
| Qwen reasoning-data SFT | Can our model learn from Qwen-written SQL and reasoning? | One 8M-token run, SQL plus abstention, without direct SQL targets | 1,832/3,061 historical validation matches | [Training](qwen_sft/full/takeaways.md), [execution](qwen_sft/execution/takeaways.md) |
| Zero-thinking data preparation | Where do direct-answer targets come from? | Qwen generated SQL-only answers for training questions | 39,754 accepted direct-answer targets; this step did not train our model | [Data](qwen_sft/zero_data/takeaways.md) |
| Zero-thinking SFT | Does adding direct-answer supervision help? | Fresh 8M-token run; 25% of SQL draws use direct answers | Historical original-prompt accuracy rose from 59.85% to 61.71% | [Run](qwen_sft/zero_8m/takeaways.md) |
| A/B/C mixtures | What changes when abstention or chat is added? | A: SQL; B: SQL + abstention; C: SQL + abstention + chat | A and B were close; C scored lower on SQL and spent almost half its tokens on chat | [A/B/C](qwen_sft/abc/takeaways.md) |
| Paired reasoning instructions | Does asking the same question with more thinking help? | Each of 288 questions receives low, medium and high instructions | Low to high fixed 23 answers and broke 40 | [Paired comparison](qwen_sft/paired/takeaways.md) |
| High-target audit | Are the saved high-thinking SQL targets reliable? | Execute all 13,110 Qwen targets and their references on matching fixtures | 7,454 matched; 4,588 differed; 1,068 Qwen queries failed | [Audit](../../pretraining_experiments/qwen_sql_teacher/high_budget_audit/takeaways.md) |
| Filter + token shares | Does filtering high targets and controlling token exposure help? | Fresh 8M-token SFT with 7,454 retained high targets and a token-share sampler | No overall accuracy improvement against a matched-engine baseline | [Token shares](token_share/takeaways.md) |
| Filter + original sampler | What happens if we filter but keep the old sampling algorithm? | Fresh 8M-token SFT with the same filter and original example probabilities | High accuracy rose slightly; overall accuracy stayed close to baseline | [Original sampler](filtered_original/takeaways.md) |
| Pretrained/SFT weight blend | Can mixing the two checkpoints improve SQL? | 20% pretrained + 80% filtered SFT weights; no further training | Original-prompt accuracy fell from 60.05% to 57.76% | [Blend](pretrained_sft_soup/takeaways.md) |

The [forgetting baseline](../sequential_behavioral_forgetting/takeaways.md) is
a separate two-stage experiment: train zero/low behavior, then train only high
behavior. The [mitigation comparison](../catastrophic_forgetting_mitigation/results/20261213-mitigation-v2/Takeaways.md)
compares replay, adapters and weight blends from that baseline. These records
were already published; they are not additional A/B/C runs.

## Three distinctions needed to read the results

| Term | Meaning here | What it does not imply |
| --- | --- | --- |
| 8M-token run | About eight million non-padding student input tokens, including prompts and answers | Eight million examples, eight million answer-only tokens, or training Qwen |
| Thinking budget | Requested maximum reasoning length, measured with the student tokenizer | An instruction that must use every available token |
| Example probability | Chance of drawing an example from a source | The same fraction of training tokens; long chat/reasoning examples use more tokens |

The early optimizer diagnostics used the original caps: zero 0, low 400,
medium 450 and high 1,024 reasoning tokens. The regenerated Qwen reasoning
release uses low 55, medium 79 and high 512; zero has no thinking block.
Existing abstention targets retain their own caps. Reports from these phases
must not be treated as measurements under one unchanged format policy.

## Which accuracy numbers are comparable?

SQL accuracy is agreement with the reference result on a populated MySQL
fixture. It is useful evidence, not proof of correctness on all databases.
Format, reasoning-length adherence and abstention are separate measurements.

The historical A/B/C reports used batched Transformers and the earlier judge.
Later filtering reports use vLLM and an updated judge that also compares column
counts for empty results. The original mixture B was regenerated/rescored for
those later comparisons. Its 61.71% historical rate and 60.24% matched-engine
rate are two evaluations of the same reference checkpoint, not two training runs.
Keep both with their original settings; use the matched comparison in each report.

Greedy accuracy uses one deterministic answer. Sampled pass@1 averages candidate
success, and pass@4 asks whether any of four candidates succeeds. Pass@4 uses
extra generation and a correctness oracle; it does not show that the model can
choose its successful candidate. Sampled and full greedy panels can have different
sizes, so every table states its denominator.

## What we can conclude

The historical mixture B remains a useful reference. Adding chat at fixed total
input tokens reduced SQL exposure and SQL accuracy in the tested run. Filtering
high targets changed the data mix and gave mixed results; neither filtering
recipe clearly improved overall SQL accuracy. The fixed 20/80 weight blend made
aggregate SQL accuracy worse. Longer requested thinking was not consistently
better on paired questions.

These are single-seed results. Small differences need repeated runs before a
strong ranking. No new training, data generation, coefficient sweep or distillation
result is implied by publishing this record. Full datasets and checkpoints remain
on Modal; code, compact measurements and per-experiment takeaways live here.
