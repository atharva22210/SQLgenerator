# Stage 1: no/low-thinking acquisition

Train from the pretrained initializer on 95% SQL / 5% abstention examples,
splitting no/low equally within each source. Evaluate the frozen panel before
Stage 2. Implementation: [shared trainer](../../sql_finetuning/qwen_sft/train.py).
