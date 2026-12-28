# BookSQL pilot preflight

## Question

Do compact, easy and medium examples from the official BookSQL training split give the original SFT-1 checkpoint mixed execution rewards on at least 30% of prompts?

## Prediction

Unmeasured. Compact accounting questions may provide useful variation. Published examples also include relative dates and accounting-specific filters that may make them harder than similarly sized Gretel prompts.

## Controlled settings

- Start with 200 official training candidates at release revision `7d765565a57cb2904cd0b00f6c0c156311fd3899`. Favor compact schemas and control question and SQL template repetition.
- Check overlaps against the historical SFT train, validation, and test artifacts, including Qwen derivatives and all four thinking budgets, and against known RL datasets and evaluated examples.
- Use the existing native MySQL verifier, typed reference caches, JEV, and fixture-strength checks. Compare translated MySQL gold results with the official SQLite database.
- Profile 64 accepted prompts with the original SFT-1 checkpoint, zero thinking, one greedy completion and eight samples at temperature 1. Report pass@1/4/8 and mixed-reward groups when all eight execution rewards are available. Report the number of fully scored groups.
- Expand to 400–500 verified training examples only if the mixed-reward rate reaches 30%. Keep validation database-disjoint. No policy training.

## Measured results

The official training split and populated database both returned HTTP 403 with `GatedRepo` using the project's configured Modal Hugging Face credential. Hugging Face reported that the account was absent from the dataset access list. No official BookSQL rows were downloaded, screened, or profiled. Greedy accuracy, pass@1/4/8, SQL parseability, and mixed-reward rate are unmeasured. No combined BookSQL release, sampling manifest, or training run was created.

The project volume lists the existing SpiderMan/MySQL, Gretel, Qwen-unused, and 60:40 business releases, plus the external-source experiment. This supplies an inventory for the RL overlap audit. No candidate-level audit ran.

## Explanation

GitHub's official DATA directory directs users to Hugging Face for both source files. The publisher grants access through the Hugging Face account. [Official DATA directory](https://github.com/Exploration-Lab/BookSQL/tree/main/DATA) · [BookSQL access page](https://huggingface.co/datasets/Exploration-Lab/BookSQL) · [Modal access check](https://modal.com/apps/rl-exp/main/ap-LeE0DJlUXAy6OjxNjZe2kG)

## Limitations

The paper reports one underlying database with seven tables. Different BookSQL question splits or physical copies of that database cannot establish database disjointness. BookSQL training can use the accounting database while the combined release continues evaluating on the existing independent validation fixtures. [BookSQL paper](https://aclanthology.org/2024.naacl-long.28/)

## Next experiment

Once the account behind the Modal secret has BookSQL access, or authorized official local files are available, run the initial 200-candidate screen and 64-prompt profile before deciding on expansion.
