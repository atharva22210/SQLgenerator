# Existing Qwen answers: unused-example provenance gate

## Question

Can existing Qwen-generated Gretel answers supply a new execution-ready RL
curriculum without reusing questions admitted to SFT or distillation?

## Prediction

High-budget filtering alone probably does not create unused questions: the
same source question can already appear in the zero, low or medium pool.
This was a prediction before counting, not an evaluation result.

## Controlled settings

- Original initializer: `/vol/sft/runs/qwen-filtered-high-token-share-8m-20261215-v1/latest.pt`.
- Initializer SQL release SHA256: `6773605510e81731e3d38f66c03e9f8250861b3b56ad56d093e2874b6f50248d`.
- Reviewed saved job inputs, published budget manifests, initializer config,
  244 history entries, available exposure metadata, and distillation source code.
- Budget changes do not create new examples. Source IDs are excluded across
  budgets; normalized question/schema identities also exclude duplicate exports.
- Complete consumed-ID history across runs is unavailable. Per the requested
  fallback, exclude the whole admitted pool, rather than assume an unlogged
  example was unused. This does **not** establish that every admitted row was
  actually presented during training.
- No new Qwen generation, model updates, or changes to existing datasets.

## Measured results

| Gate | Distinct source tasks |
|---|---:|
| Existing Qwen job candidate universe, including failed generations | 39,759 |
| Published Qwen training pool, union across budgets/releases | 39,755 |
| Outside that training union | 4 |
| Usable saved references among those four | 0 |
| Final accepted unused RL examples | **0** |

The remaining source IDs and their existing positive-budget rejection evidence:

| Source ID | Existing reason | Concrete issue |
|---|---|---|
| `429` | `mysql_parse_error` | Median calculation uses expressions/subqueries in MySQL LIMIT/OFFSET. |
| `488` | `mysql_parse_error` | Reserved word `as` is used as an unquoted table alias. |
| `9936` | `mysql_parse_error` | Another median calculation with unsupported LIMIT/OFFSET expressions. |
| `31151` | `expected_one_readonly_query` | The question and saved Qwen answer request an UPDATE. |

All four also have cached zero-generation `teacher_format_or_parse` exclusions.
The source SQL stored in `inputs.parquet` is the original Gretel answer, not
an alternative Qwen answer; it was not substituted to manufacture eligibility.
Saved questions and Qwen outputs were inspected alongside the rejection records.

JEV requests: **0**. New native execution and fixture-mutation checks: **0**.
GPU inference/training: **0**. Existing static decisions resolved the gate before
those stages. SQL accuracy, pass@1/4/8 and mixed-group percentage are **not
measured**, since there are no eligible prompts. No validation split or RL-ready
dataset was published from these rejected candidates.

## Explanation

The zero-budget release already covers 39,754 source tasks. A question dropped
from high training is usually still present in another training budget. Thus
there is no substantial independent Qwen-answer reserve under the conservative
admitted-pool exclusion rule. The four residual tasks are failed outputs, not
a new curriculum waiting to be evaluated.

`baseline-exposure.json` contains aggregate counters rather than consumed IDs.
Its 8,000,121-token total also differs from this initializer's 8,000,025 tokens;
it cannot establish exact consumption for this checkpoint. The initializer
history and published configuration remain separately preserved in evidence.

## Limitations

- This audit does not prove that all admitted tasks were consumed. Exact
  consumption reconstruction across every historical run was not available.
- Global pretraining overlap coverage remains incomplete.
- Normalized question/schema matching is not a semantic paraphrase detector.
- Existing rejection evidence was reused. No new semantic, native execution,
  fixture-strength or SQL-accuracy claims are made for these four rejected tasks.
- Only CPU artifact inspection was used. Exact billed CPU cost was not retrieved;
  there were no new JEV requests or GPU charges from this audit.

## Next experiment

No profiling was launched: a clean 32–64-prompt sample cannot be drawn from
zero accepted examples. Expanding to 1,000–2,000 requires changing the available
source material or supplying complete historical exposure evidence that can
safely recover a larger unused subset. Neither was assumed or performed here.

## Artifacts and reproduction

Persistent Modal workspace: `rl-exp`, volume: `sqlgen-sft-data`.
Audit folder: `/vol/rl_data/qwen-unused-provenance-20261228-v1/`.

- `report.json`: counts, initializer config, history fields, final gate status.
- `pool-evidence.json`: manifest checksums and per-budget source-ID sets.
- `run-configs.json`: available run configurations.
- `remaining-evidence.json`: raw zero answers, cached exclusions and exposure metadata.
- `positive-budget-evidence.json`: saved positive-budget outputs and decisions.
- `eligible-records.json`: empty audit result, **not a training release**.
- `Takeaways.md`: this report.

CPU audit stages use the existing pinned MySQL audit image; local orchestration
uses the repository virtual environment. No new dependencies were introduced.
Run `modal run --profile rl-exp -m RL.qwen_unused_curriculum.run::main`, followed
by `::inspect`, `::resolve`, and `::document` only when reproducing this audit.
The four focused provenance tests pass, and the new Python modules compile.
