# Attention-only LoRA

Train Q/V adapters only: rank 16, alpha 32, AdamW peak 3e-4. The entire Stage 1
backbone stays frozen, and the same adapter stays active for all budget requests.
Implementation: ../adapters.py. Results: records/lora_attention_r16/.
