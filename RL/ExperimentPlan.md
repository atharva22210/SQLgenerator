# RL experiments for our 50M SQL model

Can we get more SQL questions right on the first try while staying within our budget?

We’ll start with our original SFT-1 model. We’ll review each experiment together before starting the next one.

## What one training run looks like

- We have [1,481 training questions and 250 separate validation questions](external_source_profile/business_pool/takeaways.md). We’ll give every training question equal weight.
- For each question, we ask the model to write eight answers. We call this **K=8**. All eight attempts get the same thinking budget.
- We run the SQL. A correct answer earns 1 and a wrong answer earns 0. If the database fails, we retry or leave the result unscored.
- In every RL training experiment, monitor the trainer/sampler importance ratio on each fresh batch before updating the weights. Compare it with [Experiment 0](vllm_rollout_correctness/Takeaways.md).
- After 64 questions, we use the 512 answers to update the model once. Then the updated model writes fresh answers.

One **pass** means visiting every training question once. One **cycle** takes four passes. Each question gets every thinking budget exactly once — zero, low, medium and high.

At K=8, one cycle is 47,392 answers. We expect roughly 5 million generated tokens. We’ll measure the actual total and cost.

## Before training

- [ ] **[Local dashboards](local_training_dashboards/README.md).** Check that both laptops show the same training charts and that restarting a run doesn’t lose or duplicate results.
- [x] **[Experiment 0](vllm_rollout_correctness/Takeaways.md).** Conversion and alignment passed. Continue with BF16 and defer the FP32 comparison.
- [ ] Review [SQL verifier evidence](verifier/Takeaways.md) separately.
- [ ] Record how well SFT-1 answers SQL questions, follows each thinking budget and asks for clarification when information is missing. We’ll compare every trained model with these starting scores.

## Experiment 1 — Which setup should we use?

Use the same 64 questions and eight attempts per question for each comparison.

| What we’ll try | What we’ll check |
|---|---|
| L4, A10 and L40S GPUs | How long does each take to generate 512 answers? How much does it cost? |
| Let vLLM work on 64, 128, 256 or 512 answers at once | When does increasing this number stop helping? Does the GPU run out of memory? |
| Change one vLLM setting at a time | Can we generate 512 answers faster without changing answer quality? |
| Run more SQL checks in parallel | Does the GPU have to wait for scores? |
| Run vLLM and PyTorch together on one GPU | How long does a full training update take, including scoring and copying the new weights? Can we save and restart safely? |

### How we’ll control cost

1. Before spending anything, agree on a maximum cost and time for Experiment 1. **We haven’t set those limits yet.**
2. Start with one short test on each GPU. Record the minutes and dollars spent, including the CPU that checks SQL.
3. Repeat the most promising setups with training included. Use those results to estimate the hours and dollars for one full cycle.
4. Stop when we reach either limit. Review the results before spending more.

**Decision.** Pick the cheapest setup that can finish a cycle in the time we have. Compare three ways to run training. Start with both programs on one GPU. Then price two GPUs that take turns, and two GPUs that work at the same time. For the last option, check whether learning suffers when answers come from an older model. Review the cost before each test.

## Experiment 2 — How many answers should we generate per question?

Start with GRPO at K=8. Reward correct SQL only. Then repeat from SFT-1 with K=4 and K=16 on the same hardware.

- [ ] Which model gets more validation questions right on its first try?
- [ ] Which gives us the biggest improvement for the same money or time?
- [ ] Does the answer change after each model has seen every question under all four budgets? K=16 costs more attempts per question, so we’ll report that cost too.

**Decision.** Choose K for the remaining experiments. Keep eight if there’s no clear advantage to changing it.

## Experiment 3 — What did GRPO learn or forget?

Compare the model we chose in Experiment 2 with SFT-1 on the same questions.

- [ ] Can it still solve SQL questions from our original dataset?
- [ ] Does it stay within the requested thinking limit and finish the SQL?
- [ ] Does extra thinking actually lead to more correct answers?
- [ ] Does it ask for clarification when information is missing? Does it still answer when it has enough information?

**Decision.** Keep the simple reward if it works. If the model often exceeds its thinking limit, try giving slightly less credit for correct answers that go over budget. Change one rule at a time and repeat the checks.

If the model forgets when to ask for clarification, test a separate run that includes practice on our original clarification examples. The new SQL questions alone don’t teach that skill.

## Experiment 4 — Which training algorithm works best?

Compare GRPO, Dr. GRPO and GSPO. Start each from SFT-1 with the same questions, thinking budgets, K and reward.

- [ ] Which model gets more questions right after one cycle?
- [ ] Which learns faster per dollar and per hour?
- [ ] Which preserves the skills we checked in Experiment 3?

For GSPO, we’ll test two updates using the same answers. We’ll also run GRPO with two updates so we can tell whether any gain came from the algorithm or simply doing more training.

**Decision.** Choose the simplest method that meets our accuracy, cost and skill requirements. Review the results before paying for another cycle.

## What we’ll write down after each experiment

Save a short `Takeaways.md` alongside the experiment code.

- What did we expect?
- What did we change and what stayed the same?
- What happened? Include the scores, time, cost and links to the charts.
- What might explain the result? What are we still unsure about?
- What did we decide, and what should we try next?
