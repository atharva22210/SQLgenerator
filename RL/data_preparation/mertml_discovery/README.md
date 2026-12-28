# MertML source discovery

This investigation is bounded to 15 minutes of the final preparation window.
It does not convert SQL, invent fixtures or automatically ingest records.

```bash
modal run --detach --profile rl-exp --env main -m RL.data_preparation.mertml_discovery
```

The public source is pinned to `01b2c292b4f0f4341c7362037380765910f7a3b0`.
The implementation preserves raw JSON and README, inventories schema problems,
uses existing scope-aware static checks, compares normalized questions against
available SpiderMan/Gretel sources, then screens a deterministic stratified100
sample with one overall `jev-1.16.0` Choice question. This protocol is reported
separately from the earlier six-aspect audit.

Results live in `rl-exp/main`, volume `sqlgen-sft-data`, under
`/rl_data/rl-mysql-20261226-v1/discovery/mertml-20261226-v1/`.
No fixture data is synthesized. Missing licensing metadata and pretraining
coverage are explicit limitations, not assumptions of permission or disjointness.
