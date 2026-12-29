# 1E.3 · How much training time does padding cost?

We held the 512 saved answers from [1E.2](../exp_1e2_grpo_correctness/README.md) fixed so different response lengths could not distort the comparison. Run 1E.2 collection first if its verified batch is missing. No new generation, SQL execution or learning across steps occurs here.

Each replay resets to the same model and optimizer state. We changed how many answers the GPU processed at once and whether we grouped similar lengths after assigning advantages. Each answer kept its original group credit. The profiler separated the policy and reference passes, backward pass and diagnostic work. We ranked settings by the two uninstrumented timings in opposite orders.

## Reproduce from the repository root


[Results and method](Takeaways.md). The first command spends A10 time. The second rebuilds the offline comparison using the results path printed by the first.

```sh
.venv/bin/modal run -m RL.infrastructure_selection.part_b_rl_profiling.exp_1e3_trainer_efficiency.efficiency
.venv/bin/python -m RL.infrastructure_selection.part_b_rl_profiling.exp_1e3_trainer_efficiency.efficiency_report artifacts/rl/1e3/1798557857524023000/results.json
```

The HTML report shows the timing breakdown and memory trade-off. The replay favored 32 sorted answers, but the longest response was only 320 tokens. [1F](../exp_1f_colocated_rl/Takeaways.md) tested the same choice with a resident sampler and live answers and settled on 16.
