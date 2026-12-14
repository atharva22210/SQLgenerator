# Weight interpolation and model soups

Evaluate Stage 1/naive Stage 2 blends, a pretrained/Stage 2 blend, and a soup
of two compatible all-linear LoRA checkpoints. Architecture, native keys and
shapes must agree. Merge each adapter into full dense weights before averaging;
never average A/B factors independently. No training is required, but vLLM
generation and MySQL scoring still run. See ../merging.py.
