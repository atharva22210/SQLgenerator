# SQL-first retry pilot record

We reused the 62 failed prompts from the [first regeneration pilot](HintPilot.md)
and kept the 50M SFT checkpoint frozen. We tested an ordinary second draw
and a two-stage repair against the already saved one-step hinted retry.
Both first stages used the same per-row retry seed and sampling temperature.
The prompts differ, so matching the seed does not make all token draws
identical.

For the two-stage method, the first step asks for direct SQL and gives the
same type of feedback as the prior hinted retry. The result must match the
training fixture before the next step. At zero, we keep the verified SQL
in the requested zero format. At the other budgets, we ask for a
budget-limited explanation of that exact query, keep the verified SQL
unchanged, and run the normal verifier again.

| Original budget | Failed first attempt | Unhinted retry passed | One-step hint passed | SQL-first query matched | SQL-first final answer passed |
|---|---:|---:|---:|---:|---:|
| Zero | 14 | 4 | 2 | 2 | 2 |
| Low | 12 | 3 | 1 | 1 | 0 |
| Medium | 17 | 3 | 0 | 4 | 4 |
| High | 19 | 3 | 2 | 2 | 2 |
| Total | 62 | 13 | 5 | 9 | 8 |

An ordinary retry rescued 21.0%, the one-step hinted retry 8.1%, and the
two-stage method 12.9%. SQL-first found four accepted answers that the ordinary retry missed.
The union was 17 of 62. These are paired pilot counts from one draw per
strategy.
The SQL-first strategy uses an additional generation for each matching
nonzero-budget query.

One low-budget query matched, but its explanation used 56 tokens and failed
the 55-token cap. Two of the eight accepted SQL-first answers matched empty
results. Manual inspection also found explicit explanation-SQL contradictions.
One medium explanation claimed an AVG and GROUP BY, although its query
only joined two tables and selected a column. One high explanation claimed
coverage of two countries, while its query filtered to Mexico only. Execution
agreement and formatting checks cannot catch either explanation error.

The follow-up made 131 additional generations and reused the saved one-step
hinted retry. Its resumed run took 2 min 42 sec, including cached stages.
A SQL parser recursion error on a generated query interrupted the first
attempt. The scorer now rejects such candidates and still fails the run
on fixture or reference errors. The follow-up reused the saved generations
after that fix. No model training was run.

## Relation to previous methods

[STaR](https://arxiv.org/abs/2203.14465) uses the known answer to elicit an
explanation when the model fails to solve a training question. This
motivates giving our model an already verified query before writing a
budget-specific explanation. [ReST-EM](https://arxiv.org/abs/2312.06585)
uses generate, filter, and train, so repeatedly sampling ordinary answers
and applying the verifier is also a useful control.
[SQL-PaLM](https://arxiv.org/abs/2306.00739) uses execution feedback
as a selection idea for text-to-SQL, with its own evaluation setup.

## Decision and follow-up

The [ordinary retry pilot](PlainPass3Pilot.md) followed the decision
below. The full dataset used ordinary draws, with no repair text.

### Original decision

Use an ordinary second draw as the default retry in the next dataset
check. Keep SQL-first as a candidate fallback for the budgets where it
added coverage, with a separate check of whether its explanation agrees
with its SQL. Do not mix these constructed traces into the training
dataset based on the fixture result alone.

[Follow-up scores](sql-first-followup-summary.json) ·
[Modal run](https://modal.com/apps/ansh251/main/ap-evLQJVoqLAHgeJgWLjA68S)
