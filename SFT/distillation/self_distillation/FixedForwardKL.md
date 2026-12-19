# Fixed-dataset forward KL with the 50M student

## Why this experiment

We want to see whether the 50M SFT model benefits from learning on its own
verified answers. The [pass@3 check](PlainPass3Pilot.md) supports up to three
independent draws per training prompt without adding a repair prompt. We
verify each candidate and stop sampling once that prompt has passed.

## Dataset construction

The source data has roughly 40,000 original SQL questions, with direct and
reasoning versions in the published training pool. The full run can draw up
to 8,192 existing prompts per budget. It uses balanced prompt shards of 256
per budget, stops collection after enough verified input tokens, and keeps
one passing answer and the original prompt for each ID. The reference SQL
and fixture are joined from training records only. No training references,
fixtures, or hints enter the ordinary student prompt.

The collector aims for 2.1M verified input tokens to allow for additional
teacher context and whole-example boundaries. The trainer checks the frozen
dataset's checksum and that it has 2M usable tokens after context filtering.
It shuffles once with seed 42 and consumes examples without repeating
them. The actual dataset and its per-attempt and per-budget counts are saved
under `/vol/sft/distillation/self_distillation/fixed-plain-three-draw-2m-v1/`.

## Forward KL and evaluation

The student starts from the existing 50M SFT weights. A frozen copy sees
the same user prompt plus the training reference SQL. Each model scores the
same saved response tokens. The next-token KL is averaged over response
positions and the same tokenizer is used on both sides. The student uses
2M input tokens, a 16,384-token batch target, Muon with peak learning rate
0.0003, AdamW companion rate 0.00003, 3% warmup, cosine decay, and gradient
norm clipping at 1.

Score the original 50M SFT checkpoint and the trained checkpoint with the
same ordinary prompts and MySQL judge. Use the original 3,061-query
evaluation and report the separate paired 576 zero-budget prompts. No
updates or new generations from the student enter the frozen dataset
during training. The matched cross-entropy run below used exactly the
same verified answers and a different target at each answer position.

## Status

The frozen dataset, 2M-token training run, and both full evaluations
are complete. See the [measured takeaway](FixedForwardTakeaways.md) and
[full results](fixed-forward-full-comparison.json).
[Modal run](https://modal.com/apps/ansh251/main/ap-ogzcnXYVyqgC3dTbAbZKSU)

A read-only [teacher context check](teacher-context-check.json) scored 16
accepted training responses with and without reference SQL. The mean
negative log probability per generated SQL token was 0.055 under the ordinary
prompt and 0.115 under the reference prompt. The reference changes the signal
and does not always favor the exact sampled query. Equivalent SQL can use
different words or operations. This probe does not measure whether training
with the reference improves execution on held-out prompts. [Modal run](https://modal.com/apps/ansh251/main/ap-ogzcnXYVyqgC3dTbAbZKSU)

## Matched cross-entropy comparison

The second run used cross-entropy. It reused the verified
pass@3 dataset and the original 50M SFT checkpoint. Both runs used the same
example order, context eligibility filter, optimizer, learning-rate
schedule, batch size, and 2M student input-token budget as forward KL.
The saved assistant tokens and EOS are the targets. The student receives
the ordinary prompt with no hint or reference SQL. The comparison checks
that the two runs processed the same number of examples, updates, and
input tokens, and that the dataset checksum agrees.

We reused the matched baseline and evaluated the new checkpoint on the same
3,061 original queries and 576 paired zero-budget prompts. Estimated
training and evaluation GPU cost before launch was $0.20 to $0.40 at
[Modal list prices](https://modal.com/pricing), with CPU and memory
charged separately. The evaluation is complete. See the
[matched cross-entropy takeaway](FixedCrossEntropyTakeaways.md). [Modal cross-entropy run](https://modal.com/apps/ansh251/main/ap-WqF7VK9HhPAG7nrphPNwzH)
