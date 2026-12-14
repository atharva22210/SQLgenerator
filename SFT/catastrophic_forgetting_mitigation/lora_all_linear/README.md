# All-linear LoRA

Adapt Q/K/V/output and FFN gate/up/down. Compare rank 16, alpha 32 at LR
5e-5/3e-4/1e-3; include rank 64, alpha 32 at 3e-4 as the rsLoRA control.
Each LR starts independently from Stage 1. See ../adapters.py and ../config.py.
