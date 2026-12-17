# Earlier SFT optimizer and generation diagnostics

These experiments used the earlier SFT targets, before the refreshed Qwen
reasoning and direct-answer releases. They are not the Qwen 8M mixture B run.
Their original thinking caps were zero 0, low 400, medium 450 and high 1,024.

| Experiment | Purpose | Takeaways | Code |
| --- | --- | --- | --- |
| Two-update training smoke | Check loading, masks, updates and loss logging | [Smoke](training_smoke_takeaways.md) | [Training](training_smoke.py) |
| Optimizer search | Compare LR, optimizer, batch and decay at equal screen budgets | [Search](search_takeaways.md) | [Search](search.py) |
| Eight-question generation check | Compare loss with actual SQL and length behavior | [Small panel](checkpoint_eval_takeaways.md) | [Evaluation](checkpoint_eval.py) |
| Paired held-out questions | Ask the same questions at four budgets | [347-question panel](paired_development_takeaways.md) | [Evaluation](checkpoint_eval.py) |
| Previously seen questions | Check 50 sampled consumed training questions | [Seen panel](seen_training_takeaways.md) | [Evaluation](checkpoint_eval.py) |
| Training continuation | Compare 8.192M and 16.384M input tokens | [Continuation](token_budget_evaluation_takeaways.md) | [Evaluation](checkpoint_eval.py) |

The 347-question panel was stopped early to limit cost. It is not the later
288-question low/medium/high comparison on the refreshed Qwen checkpoint.
The shared tracking helper remains in [tracking.py](../tracking.py).
