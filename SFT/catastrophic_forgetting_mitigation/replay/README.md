# Data replay

Compare 85/15 high/old input-token replay with 80/15/5 high/old/pretraining.
The old stream includes no/low SQL and abstention. See ../sampling.py and
../config.py; both arms reuse the shared Muon training loop. Independent
Takeaways.md files are generated under results/<label>/records/replay_*/.
