# LoRA+

All-linear rank 16, alpha 32. AdamW uses A peak 1e-4 and B peak 8e-4,
preserving the ratio throughout warmup/decay. Optimizer groups contain only
the adapter factors. See ../adapters.py and ../config.py.
