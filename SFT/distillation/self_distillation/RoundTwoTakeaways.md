# Second round of verified self-training · paused before training

## Question and prediction

Can the [first CE checkpoint](FixedCrossEntropyTakeaways.md) improve on
1,940/3,061 matches by learning from its own fresh verified answers?
Retries may add harder examples. Their effect on held-out accuracy is unknown.

## Settings and saved data

The generator was the 63.38% checkpoint. Each retry used a new seed on the
ordinary prompt. Only failures advanced. A pass required matching the
reference result on the MySQL fixture, valid tags and the requested length.

The December 18 volume audit found 31 complete three-attempt shards.
Of 31,527 questions, 15,323 passed on the first attempt, 2,530 more on
the second and 1,198 more on the third. These 19,051 accepted answers
contain 3,161,868 input tokens.

## Limitations and next step

Collection stopped when the Modal workspace reached its spending limit.
Two further shards had first and second attempts scored. Seven shards had
fourth-attempt scores, adding 145 passes from 2,821 remaining failures.
These partial counts have different denominators. No combined dataset,
second-round checkpoint or evaluation was produced.

The agreed next step is to consolidate existing successes once per question,
including fourth attempts, without further collection. Start from the same
63.38% checkpoint, train with CE for 2M additional input tokens and evaluate
the main and zero panels separately. No training has started.

[Initial collection](https://modal.com/apps/ansh251/main/ap-e9ROZ5mikBwjFw0tgSQH6U) ·
[Fourth attempts](https://modal.com/apps/ansh251/main/ap-MYhvP91gbnH3L5c3NXXe7m)
