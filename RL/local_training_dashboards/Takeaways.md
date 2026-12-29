# Can we recover the charts after an interrupted download?

**Question.** Can we view saved metrics locally and trust them after importing the same updates twice?

**Prediction.** Rebuilding each chart from the saved records should give one point per update, even when two downloads overlap.

**Controlled settings.** We used the [SFT-1 business validation results](../external_source_profile/business_pool/takeaways.md) and a separate [SFT-3 segment 8 history](../../SFT/easy_medium_curriculum/Takeaways.md). The [README](README.md) gives both source paths and the replay command. We ran locally with Python 3.13, Plotly 7.3.0 and TensorBoard 2.22.0. No paid compute was launched.

**Measured results on one laptop**

| Check | Result |
|---|---|
| Low-budget SFT-1 validation | 43.6% greedy, 51.2% pass@8, 46.0% mixed groups |
| Interrupted import | The previous 27 updates remained readable |
| Overlapping import, then a repeat | 54 distinct updates, 375–428, ending at 4,003,506 input tokens |
| Chart values vs saved history | All four Plotly training curves and 13 TensorBoard scalar series matched |

Sanika opened both the Plotly report and TensorBoard on her laptop and confirmed that the charts were visible. The second laptop check is still pending.

**Explanation.** The importer recognizes repeated records by update number. It stops if two records disagree or a step is missing. Rebuilding the output keeps old points from accumulating.

**Limitations.** This tested local file recovery. It didn’t restart a trainer or measure live synchronization. The histories are from earlier SFT work. They tell us nothing about RL accuracy or cost.

**Next experiment.** Repeat the same check on the second laptop. Before running the model and SQL verifier checks, agree on a spending limit and estimate whether the proposed sample fits.
