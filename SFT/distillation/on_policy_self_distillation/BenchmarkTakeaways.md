# A10 versus H100 for on-policy training

## Question and prediction

Can a faster GPU reduce both time and cost? At [Modal list prices](https://modal.com/pricing)
of $0.000275/s for A10 and $0.001192/s for H100, the H100 needs 4.33×
the throughput to break even on GPU charges.

## Controlled settings and measured results

[Benchmark](benchmark.py) ran three optimizer updates on the same 192
prompts, from the same 50M SFT weights, with 16 rows per budget per update.
[Raw timers](sqlgen-timing.json) include generation and optimization in
each update. Divide the final cumulative input count by summed update time.

| GPU | Update time | Input tokens/s | Answer tokens/s | GPU cost per million input tokens |
|---|---:|---:|---:|---:|
| A10 | 71.14 s | 509 | 303 | $0.54 |
| H100 | 45.69 s | 768 | 448 | $1.55 |

## Explanation and limitations

H100 was 1.51× faster at 2.87× the GPU cost per token. Both are viable
depending on the priority. Rollouts took 95% and 92% of update time.
A10 generated 21,542 answer tokens with two capped outputs. H100 generated
20,447 with none. Long outputs slow the entire batch. One short trial cannot
predict a full run reliably. Estimates exclude setup, checkpoint writes,
evaluation, CPU and memory. The earlier full A10 run averaged 718 input
tokens/s including training overhead, illustrating the sampling variability.

## Next experiment

The [wider run](WideTakeaways.md) used the A10. Before paying for a larger GPU,
benchmark length-bucketed decoding on the same prompts and fixed lengths.
