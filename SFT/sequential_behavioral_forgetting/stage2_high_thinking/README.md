# Stage 2: high-thinking adaptation without replay

Inherit Stage 1 weights and initialize fresh optimizer state. Train on high
SQL only. Compare fixed validation prompts at 2M, 4M and 8M input tokens
against Stage 1; resume calls preserve this stage's schedule and momentum.
