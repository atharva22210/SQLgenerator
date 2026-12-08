# Choosing depth and width for SQL pretraining

The first milestone completed: [three 6x512 LR calibration runs at 40% SQL
document probability](calibration.md), with fixed weight decay 0.1. Peak Muon LR
0.02 was the best tested setting under the new initialization, while the old
SQL40 recipe still had lower observed loss. See
[plan.py](plan.py), [launch.py](launch.py), and [takeaways.md](takeaways.md).
The remaining shape and target-size comparisons below are future work.

At a fixed budget of roughly 35M trainable parameters and 32.768M input tokens, which transformer shape gives the lowest held-out SQL loss? Compare a shallow/wide model, the current 6-layer × 512-wide model, and a deep/narrow model. Use width divided by depth throughout: the reference ratio is 512/6 ≈ 85.3. This is a proposed experiment. Shape rankings and LR transfer remain unmeasured.

## Starting point and predictions

The 6×512 model with QK normalization, weight decay 0.1, Muon peak LR 0.01, and companion AdamW peak LR 0.0006 reached raw SQL validation loss 0.75436 at seed 1 in the QK/decay experiment. That establishes the center of the new LR search. The fresh 6×512 calibration winner supplies the control for comparing shapes trained with the new initialization. [Historical settings and results](../muon_qk_decay_ema/takeaways.md)

We predict that scaling the two residual output projections at initialization will limit growth of residual activation RMS across blocks. We expect the calibrated Muon LR to be usable across widths that preserve projection proportions. Whether a deeper model benefits from a smaller LR is open. Before launch, record the team's predicted shape ranking and the expected outcome of the deep-model LR pair.

## Parameter and learning-rate rules

Let L be the layer count, d the model width, M = d/512, and η the selected peak Muon LR. For a linear weight, fan-in is the number of input features to that particular projection.

| Component | Proposed rule |
| --- | --- |
| Query, key, value, MLP gate and up projections | Initialize from a zero-mean normal distribution with standard deviation 1/√fan-in. |
| Attention output and MLP down projections | Use standard deviation 1/√(2 × L × fan-in). Each block contributes two residual branches. The down projection uses the MLP intermediate width as its fan-in. |
| All hidden matrix updates | Keep the existing PyTorch Muon shape multiplier √max(1, fan-out/fan-in), applied once. Carry η across widths. Proportionally doubling both matrix dimensions preserves that multiplier. |
| Tied token embedding and normalization weights | Preserve embedding initialization at standard deviation 0.02 and existing norm initialization. Keep both AdamW peaks at 0.0006, including in the depth-discount run. |
| Vocabulary logits | Divide the tied output projection by M before computing training loss, validation loss, or generation scores. At width 512 this is the identity. The input embedding lookup uses the shared weights directly. |
| Depth adjustment | Start every shape at η. For the deep shape alone, compare against Muon peak η × √(6/L). At 12 layers the alternative is 0.707η. |

These rules define a joint training recipe. The width comparison includes the readout rule, so its outcome measures shape performance under that rule. It cannot independently estimate the effect of dividing logits by M. [Model and loss paths](../../model/transformer_35m.py) · [Optimizer groups](../../training/optimizers.py)

## Six full runs at 35M

| Runs | Shape | Peak Muon LR | Decision |
| --- | --- | --- | --- |
| 1–3 | 6×512, each trained from the same fresh initialization | 0.005, 0.01, 0.02 | Select η by lowest final raw SQL validation loss and reuse that run as the reference. |
| 4 | Shallow/wide | η | Compare with the reference at matched token exposure. |
| 5 | Deep/narrow | η | Complete the three-shape comparison under one base LR. |
| 6 | Same deep/narrow architecture and starting weights as run 5 | η × √(6/L) | Measure the depth discount directly against run 5. |

Before launch, enumerate valid shapes against the actual tokenizer vocabulary. Keep head dimension 64, the 2:1 query-to-KV head ratio, and the MLP expansion near 1408/512. Count trainable parameters with the tied vocabulary matrix counted once. Choose one candidate on either side of the reference as close as practical to its actual parameter count. Record layer count, width, intermediate width, head counts, d/L, exact parameters, and percentage difference before seeing any losses. The examples above illustrate the LR arithmetic; final candidate dimensions depend on this count.

Use the shared training loop and the same tokenizer, packed data stream, mixture, seed 1, context length, clipping at 1, QK normalization, decay 0.1 on matrices and zero on norms. Pin the corpus manifest and mixture ID before launch. Use 32,768 tokens per update and 1,000 updates per run, with 100 warmup, 700 stable, and 200 decay updates. Evaluate raw checkpoints on the same 128 validation batches per corpus at seed 12345. [Reference schedule and evaluation](../muon_qk_decay_ema/README.md)

## Cost, checks, and interpretation

The six runs consume 196.608M training tokens in total, plus smoke tests and any repeats. Before the sweep, use a bounded smoke run on each shape to check memory fit and finite loss, verify the intended optimizer-group LRs and readout scaling, and inspect actual W&B history and charts. On a fixed probe, record residual RMS by block and update-to-weight RMS for expanding and contracting projections. Measure tokens per second and peak GPU memory for each shape to estimate GPU-hours before launching the full runs.

Report final raw SQL loss and its difference from the calibrated reference. Include English loss, exact parameter counts, throughput, and peak memory alongside it. Report runs 4, 1–3's winner, and 5 as the common-LR shape comparison, then report runs 5 and 6 as a paired depth-LR comparison. If a result depends on a small loss gap, repeat the relevant pair with matched seeds before selecting a shape or adopting the discount. Report individual values, seed count, mean, and sample standard deviation across repeats. Record results, limitations, and the resulting decision in a separate takeaways file in this folder after measurement.

## Follow-up at 138.5M parameters

Use the selected d/L ratio as the design target, enumerate valid dimensions again, and record the achieved ratio and parameter count. The intended full-run budget is **2.2 billion tokens**, about 67.1 times the 32.768M-token reference. Before choosing a batch, specify the proposed batch-scaling equation and the reference run it uses. Calculate optimizer updates from total tokens divided by global tokens per update.

Once batch and shape are fixed, budget a short LR comparison at equal token exposure using the transferred Muon peak and 1.4 times that peak. Apply the depth discount to the transferred peak only if the paired depth experiment supports it. Select the LR before committing to the full 2.2B-token run. The 35M ranking is a prediction at this scale; a short runner-up comparison would test whether it transfers.

## Running one shape

The wide model has 3 layers, width 640, 10 query heads, 5 KV heads and MLP width 1760 (34,800,384 parameters). Both deep cases have 13 layers, width 384, 6 query heads, 3 KV heads and MLP width 1056 (34,160,384 parameters). All use head dimension 64. The measured reference is the 6×512 SQL40 calibration winner at Muon peak 0.02 and raw SQL loss 0.778605. The wide and deep cases transfer that peak. The deep-discount case uses 0.02 × √(6/13).

Our pre-run prediction is that the wide case will train faster because it executes three sequential blocks per token instead of six. Fewer blocks may cost SQL quality. The two changes and the output scaling travel together. Compare final raw loss at 32.768M input tokens and report English loss, throughput and peak reserved memory.

Run each command from the repository root and wait for its Modal app to finish. The first command uses two updates and two validation batches per corpus. The second starts from fresh weights and uses the full validation set. Each invocation uses one A10 worker for training and W&B verification. Results and resumable checkpoints live under the shape-sql40-v1 group on the training volume.

```sh
.venv/bin/modal run -m pretraining_experiments.aspect_ratio.shapes --case wide --smoke
.venv/bin/modal run -m pretraining_experiments.aspect_ratio.shapes --case wide
```

The same launcher accepts deep and deep-discount for the later comparison.
