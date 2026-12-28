# SFT-3 validation pass@16

Inference-only extension of the selected4M-token SFT-3 checkpoint on the same
219 easy/medium validation prompts. Preserve the original evaluation, model
weights and dataset. Reuse its eight completely scored T=1 samples and add eight
samples per prompt with a100,000 seed offset. Repeated SQL strings are valid
sampling outcomes; request seeds and rollout IDs must be distinct.

The existing two-A10 vLLM generator and native MySQL scorer are reused without
changing their settings: T=1, top_p=1, top_k=-1,1536 response tokens subject to
4096 context, paged KV/prefix caching and chunked prefill. No training occurs.
The coordinator stops owned calls after a20-minute bound.

`metrics.py` joins exact prompt IDs and computes unbiased pass@k for k≤16.
At n=16, pass@16 is the fraction of questions with at least one correct sample.
Unknown native rewards remain unknown; full-population lower/upper bounds are
reported, including groups whose pass@16 is already known from another success.
There is no extrapolation from the earlier pass@8.

Four focused tests passed for independent seeds/IDs, immutable cached samples,
duplicate SQL allowance, prompt identity, unavailable rewards and n=16 counting:

```sh
python -m unittest tests.test_sft3_pass16
modal run --profile rl-exp --env main --detach -m SFT.easy_medium_curriculum.pass16_evaluation.run
```

Persistent outputs in `rl-exp`, volume `sqlgen-sft-data`:

`/vol/sft/easy_medium_curriculum/sft3-20261228-v1/evaluation-8/pass16/`

This contains the checksum-bound manifest, merged rollouts, metrics and
`Takeaways.md`. New raw generation/judgment caches are in the neighboring
`pass16-extra/` directory. No original SFT-3 frozen file is overwritten.
