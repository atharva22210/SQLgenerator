# Check training charts on your laptop

Can we both follow a run without a W&B account? This check uses saved results. It needs no GPU, training job or hosted dashboard.

- **Plotly** shows SFT-1 validation results by thinking budget and four training curves from a separate SFT-3 run.
- **TensorBoard** lets you explore all 13 numeric training metrics, including loss, learning rate and memory.
- **The saved logs are the source of truth.** You can rebuild both views if a download stops or you switch laptops.

## Reproduce the check

From the repository root, use Python 3.13 and the project's locked local dependencies. The dashboard group adds Plotly and TensorBoard only on laptops that request it. The Modal training image stays unchanged.

```bash
uv sync --locked --group dashboard --inexact
mkdir -p artifacts/rl-dashboard
```

If you already have both input files, skip the downloads. Otherwise use your own authenticated Modal profile with access to the shared volume.

```bash
.venv/bin/modal --profile rl-exp volume get sqlgen-sft-data /rl_data/business-60-40-20261229-v1/frozen/goldilocks-metrics.json artifacts/rl-dashboard/goldilocks-metrics.json
.venv/bin/modal --profile rl-exp volume get sqlgen-sft-data /sft/easy_medium_curriculum/sft3-20261228-v1/epoch-8/history.jsonl artifacts/rl-dashboard/history.jsonl
```

Run the check and open the offline dashboard on macOS.

```bash
.venv/bin/python -m RL.local_training_dashboards.check_replay
open artifacts/rl-dashboard/report/dashboard.html
```

To explore the other metrics, run this command and open [TensorBoard](http://localhost:6006). Stop it with Ctrl+C.

```bash
.venv/bin/tensorboard --logdir artifacts/rl-dashboard/report/tensorboard --host 127.0.0.1
```

## What should you see?

1. Under **low** thinking, SFT-1 gets 43.6% correct on the first try and 51.2% with eight tries.
2. The SFT-3 training charts cover updates 375 through 428, with 54 points on each line.
3. The check interrupts a local import and repeats it. Both outputs should still contain each completed update once.

See [what we measured](Takeaways.md). The second laptop still needs this check.

## Use a different training log

Use a separate output folder for each run. Each line of the input file should contain one JSON record with an integer `optimizer_update` and numeric metrics such as `loss`. Include every step in the range. Conflicting copies or missing steps stop the import.

```bash
.venv/bin/python -m RL.local_training_dashboards.dashboard --history artifacts/my-run/metrics.jsonl --output artifacts/my-run/report
```

This first version reads a local snapshot. After downloading a newer snapshot, rebuild the report, refresh the HTML page and restart TensorBoard. Keep logs and generated files under the ignored `artifacts/` folder.
