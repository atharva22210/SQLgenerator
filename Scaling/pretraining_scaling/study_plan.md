# Historical experiment plan

This is the planning record. The completed study changed the LR and batch grid after the midpoint result. See the [study guide](README.md) for the runs actually performed.

Which model size and token budget give the lowest held-out SQL loss at a fixed training compute budget? Stage A compares allocations of compute. Stage B asks how far a learning-rate and batch-size recipe transfers across three training budgets. Step 0 anchors both studies to a measured 13×384 run. The numbers below are a proposed experiment. The only measured losses shown are the two historical Step 0 controls.

## Decisions and spending limit

```mermaid
flowchart TD
    S["Step 0 · try Muon peak 0.007"] --> L{"Clearly beats 0.01359?"}
    L -->|Yes| E["Try 0.0035 once"]
    L -->|No| R["Keep 0.01359 if tied or better"]
    E --> A["Stage A · three sizes at C1"]
    R --> A
    A --> F{"Does one edge clearly beat both other sizes?"}
    F -->|Yes| X{"Stage A extension available and affordable?"}
    X -->|Yes| T1["Test one size beyond that edge at the same compute"]
    X -->|No| O["Record an open edge"]
    F -->|No| I["Record interior winner or tied sizes"]
    T1 --> N{"Another scheduled column affordable?"}
    I --> N
    O --> N
    N -->|Yes| C["Evaluate three endpoints at the next compute allowance"]
    C --> F
    N -->|No| B["Close A and budget Stage B"]
    B --> P{"Would a neighboring LR change the batch choice?"}
    P -->|Yes, within reserve| T["Test one additional pair and record decision"]
    P -->|No, or budget reached| D["Stop at best observed pairs"]
    T --> D
```

Treat **$20 as the total project allowance for this study including later evaluation**. Proposed allocation: up to **$15 through B**, keeping **$5 for later work**. The reserve is a planning choice, and its sufficiency for SFT is unmeasured. Charge all smoke tests, failed attempts, evaluation and optional runs to the same ledger. Before each tranche, record actual spend and estimate its full cost from timed runs on the intended GPU, including billed startup, validation, checkpointing, CPU and memory. Allow 25% headroom on that estimate. If actual spend plus the padded estimate exceeds $15, stop with the completed comparisons. Prioritize Step 0, A's first column, and B's two middle-rung batch trials if the whole design is unaffordable.

For scale, 13×384 sustained 42.6–43.2K training tokens/s on A10. A 32.768M-token trial at $0.000275/GPU-second uses about $0.21 of training-loop GPU time. Sizes, batches and evaluation overhead change that number. Time a bounded smoke on each new shape, validate finite losses and actual W&B history/charts, and use billed wall time to update the ledger. [Historical throughput](https://github.com/atharva22210/SQLgenerator/blob/683a404/pretraining_experiments/aspect_ratio/deep_takeaways.md) · [Modal rates](https://modal.com/pricing)

## Step 0 · Choose a reference Muon LR

At 13 layers × width 384, seed 1, the same initialization and token stream gave final raw SQL validation losses of **0.771876 at 0.0135873** and **0.773093 at 0.020**. The former is the incumbent, η₀ until another setting earns its place. Use the historical recipe directly for all Step 0 comparisons. Run from fresh weights, set the candidate as the peak, and apply the existing warmup and decay. Applying a second depth discount would change the candidate. [Run records](https://github.com/atharva22210/SQLgenerator/blob/683a404/pretraining_experiments/aspect_ratio/deep_takeaways.md) · [Recipe](https://github.com/atharva22210/SQLgenerator/blob/683a404/pretraining_experiments/aspect_ratio/plan.py)

For planning decisions use **0.002 nats per target** as a provisional practical tie margin on final raw SQL loss. This tolerance is a spending decision, with no estimated seed variance behind it. A clear win means a loss decrease greater than that margin. Preserve all raw values. Our prediction is a shallow minimum near the incumbent.

| First trial | Outcome against incumbent | Decision and stop |
|---|---|---|
| 0.007 | Clear loss or practical tie | Keep 0.0135873. Stop after one new run. |
| 0.007 | Clear win | Try 0.0035 once. Adopt it only for a clear improvement over 0.007. Otherwise retain 0.007. Stop after two new runs, recording an open lower edge if 0.0035 wins. |
| Any trial | Nonfinite training | Verify input, schedule and optimizer state. If recipe is correct, record the failed rate, retain the finite incumbent and stop this search. |

0.010 lies between 0.007 and 0.01359 on a log scale. We leave it out of the initial budget because a tie already gives us a usable reference.

## Stage A · Buy different models with the same compute allowance

Use **total trainable parameters** N on the horizontal axis, counting the tied input/output matrix once. Chinchilla includes embeddings in its reported parameter count. Track non-embedding counts alongside N because vocabulary weights dominate the smallest model. Use head dimension 64, two query heads per KV head, vocabulary 32,768 and SwiGLU width 2.75 times model width. Width must be a multiple of 128 for this head layout. The reference ratio is 384/13 ≈ 29.5. The larger candidate adds three layers at the same width to stay under roughly 50M parameters. Its proximity to the reference limits resolution at the upper edge. [Chinchilla, Appendix F](https://arxiv.org/html/2203.15556v1#A6) · [Reference architecture](https://github.com/atharva22210/SQLgenerator/blob/683a404/pretraining_experiments/aspect_ratio/README.md)

| Layers × width | Width/layers | Q/KV heads | FFN width | Total N | Non-embedding |
|---|---:|---:|---:|---:|---:|
| 4×128 | 32.0 | 2/1 | 352 | 4,933,248 | 738,944 |
| 9×256 | 28.4 | 4/2 | 704 | 15,030,144 | 6,641,536 |
| 13×384 | 29.5 | 6/3 | 1056 | 34,160,384 | 21,577,472 |
| 16×384 | 24.0 | 6/3 | 1056 | 39,139,712 | 26,556,800 |

**Keep 32,768 input tokens per optimizer update throughout A.** We have a measured reference at that batch. Its optimality is an open question for B. Reading 32.768M tokens takes 1,000 updates at 32K and 500 at 64K. If only the larger models use 64K, their loss reflects both model size and fewer optimizer updates per token. Larger effective batches obtained by accumulation still execute the microbatches. Time savings depend on measured utilization and optimizer overhead. Keep microbatch four packed rows, accumulation two, context 4096, and compile off throughout A. Use the same packed stream prefix across shapes, and report unique corpus exposure, repeated passes, SQL token share and predicted targets.

For a model with L layers at this fixed batch, set the peak Muon LR to **η₀ × √(13/L)**. Step 0 calibrated η₀ at 13 layers. The depth multipliers for 4, 9, 13 and 16 layers are **1.803, 1.202, 1.000 and 0.901** respectively. Use this same rule for an edge extension and keep the resulting peak fixed across compute columns for that shape. The inverse-square-root transfer is a recipe choice to test.

Preserve depth-scaled initialization, width-scaled readout, BF16, QK norm, AdamW companion peak 0.0006, matrix decay 0.1, clipping at 1, masked packing, and 40% SQL document sampling probability. Freeze data manifest, tokenizer, seed 1 and the same SQL validation sample (seed 12345, 128 batches). Rank final raw SQL cross-entropy. Log English loss, throughput and peak memory as diagnostics. The reference implementation and results live at the pinned revision below. Verify that the training checkout includes that recipe before spending on a comparison. [Reference configuration and launcher](https://github.com/atharva22210/SQLgenerator/tree/683a404/pretraining_experiments/aspect_ratio)

### Run grid and WSD branches

Each cell below gives **optimizer updates for planning**, rounded from C/(6N × 32,768). Multiply by 32,768 for input tokens. For example, at C2 the three candidates would read about **203M, 66.5M and 29.3M tokens**. Read down a column to compare allocations. Read across a row to see how a fixed model benefits from more training.

| Model | C1 · 2×10¹⁵ FLOPs | C2 · 6×10¹⁵ FLOPs | C3 · 1.8×10¹⁶ FLOPs |
|---|---:|---:|---:|
| 4×128 | 2,062 | 6,186 | — |
| 9×256 | 677 | 2,030 | 6,091 |
| 13×384 | 298 | 893 | 2,680 |
| 16×384 | — | — | 2,339 |

**Freeze the launch grid after a compute audit.** The planning proxy 6ND includes the dense vocabulary projection through N. For this trainer, estimate FLOPs per input token from the actual Q/K/V/output and SwiGLU matrix multiplies, tied vocabulary projection, and causal attention pairs in sampled packed documents. Count multiply-add as two FLOPs, include forward and backward and the extra forward vocabulary projection from checkpointed loss. Record the convention, packed-length sample and excluded elementwise/optimizer work. Recompute each cell as round(C / estimated FLOPs per input token / 32,768). Record achieved compute, updates, input tokens and dollars. Use one convention for A and B. The ranking is conditional on this FLOP estimate and training recipe. [Chunked loss and packed attention](https://github.com/atharva22210/SQLgenerator/blob/683a404/model/transformer_35m.py)

For intuition, consider a packed row of four tokens. One four-token document has 1 + 2 + 3 + 4 = 10 allowed causal attention pairs. Two separate two-token documents in the same row have 3 + 3 = 6 pairs because each document attends within its boundaries. The vocabulary head also scores 32,768 possible tokens at each predicted position. Chunked loss recomputes that projection during backward to save memory. Both details affect the estimated work per input token. If a shape costs 10% more FLOPs per token than the proxy predicts, its token allowance at the same C becomes 1/1.10 ≈ 91% of the provisional value. That percentage illustrates the arithmetic. The actual correction comes from the audit.

For A use a common **20-update warmup** across paths, a stable plateau, then linear decay over the final 15% of each endpoint to one tenth of peak. This warmup is a pilot choice to fit even the shortest horizon. For an endpoint of U updates fork at U − round(0.15U). Restore weights, optimizer, token cursor and RNG state at the fork. Continue one copy through decay and preserve the stable path for later columns. For example, the provisional 677-update endpoint forks after 575 updates and decays for 102. Keep its stable checkpoint even when running only C1. For the last planned endpoint of a shape, keep the fork checkpoint if a later edge extension might reuse that path. Nine endpoints therefore require **four stable trajectories**, plus the shorter cooldown branches. Verify resume against uninterrupted training and inspect LR at the branch boundary in a smoke run.

| After each column | Decision |
|---|---|
| Nonfinite loss, broken resume, different validation sample, or unexpected exposure | Pause the comparison, diagnose and cost the correction before continuing. |
| Middle size clearly beats both neighbors | Record the measured winner. Estimate an interpolated minimum only if the quadratic in log N opens upward and its vertex lies inside the sampled sizes. |
| Smallest or largest size clearly beats both others | Spend at most **one optional endpoint across all of A** on the first such edge that fits the budget. Test the next size outward at the **same C**, with its own audited token budget and depth-scaled LR. Skip the extension if its padded cost would crowd out the next scheduled column or B’s two middle-rung trials. |
| No clear winner | Record the sizes within 0.002 nats of the best as a practical tie. Spend zero extra endpoints and continue if affordable. |
| After the extension, or when it is skipped | If the original edge clearly beats both its neighbors it is now bracketed. If the extension wins, record an open edge. If they tie, record the range. Advance to the next scheduled column if affordable. Stop searching this edge. |
| End of C3 or budget stop | Plot loss vs log N separately per allowance. Use supported minima to plot log N* and log D* vs log C, and loss at the selected allocations vs C. Report local slopes only when multiple budgets have bracketed minima. Three points fit a quadratic exactly. Show the measured points. |

For C1 or C2, extend below 4×128 with **3×128**, or above 13×384 with **16×384**. For C3, extend below 9×256 with **4×128**, or above 16×384 with **19×384** (about 44.1M total parameters). The 3×128 lower probe moves only a short distance in total parameters because the vocabulary matrix stays the same size. Budget **nine scheduled endpoints and at most one extra**. Higher compute columns can still answer their own allocation question when an earlier minimum remains open.

Prediction: smaller budgets may favor smaller models, and the preferred size may rise with compute. If enough cells complete, explore L(N,D) = E + a/N^α + b/D^β using all endpoints. Compare predictions with omitted endpoints and show residuals. Shared paths, single seeds and five fitted coefficients constrain the interpretation. Unstable fits and open edges are acceptable outcomes.

## Stage B · Test batch and LR transfer at fixed token exposure

Start with the middle rung to reuse Step 0. The other two rungs each need three middle-batch LR trials and two outer-batch trials. **Twelve new runs cover the default screen.** A shared pool of **two optional runs across the entire stage** caps B at fourteen. Proceed rung by rung under the dollar limit.

| Order and model | Input tokens per trial | Middle batch | Muon peaks at middle batch | Outer batches | New runs |
|---|---:|---:|---|---|---:|
| 1 · 13×384 | 32,768,000 | 32,768 | Reuse Step 0 controls and selected η₀ | 16,384 and 65,536 | 2 |
| 2 · 9×256 | 9,994,240 | 16,384 | (0.5, 1, 2) × √(13/9) × η₀ | 8,192 and 32,768 | 5 |
| 3 · 16×384 | 49,938,432 | 65,536 | (0.5, 1, 2) × √(13/16) × η₀ | 32,768 and 131,072 | 5 |

Budgets are common multiples of all batches in each rung. Use the historical 10% warmup, 70% stable, 20% linear decay to one tenth of peak across B, rounded to whole updates. Preserve the historical middle control exactly. Keep compile off. For batches below four rows, use two-row microbatches and verify the same packed token stream and target-weighted loss. Change accumulation to realize each effective batch. Preserve all other recipe settings and record actual token totals, update counts and group LRs. Stage A endpoints have a different cooldown and serve a different comparison.

At the middle batch select the lowest finite final loss, preferring the rate closest in log space to the rung's center within the tie margin (middle rung inherits Step 0). For each outer batch B, use η = η_middle × √(B/B_middle) for the **Muon peak only**. Keep the companion AdamW peak fixed. For example, on the 9×256 rung the middle batch is 16,384. If its selected peak is 0.010, the 8,192 trial uses 0.00707 and the 32,768 trial uses 0.01414. The selected middle LR already incorporates the depth search. Apply only the batch factor when moving to an outer batch. Its transfer to Muon and the shallower/deeper LR multipliers are predictions. At each rung the five pairs screen joint settings.

| Observation | Next action |
|---|---|
| An outer pair clearly beats the middle pair | Record that pair as the observed winner. Stop the rung if it clearly beats the other outer pair too. |
| Middle wins clearly against both outer pairs | Keep middle and stop. The outer batches have each been tested at one LR. |
| Two batches are within the tie margin of the best loss | Prefer higher measured throughput among tied pairs. If an outer batch could change the recipe and reserve remains, use **one** follow-up there at η_middle (the unscaled middle-batch LR). This directly tests the square-root adjustment. If both outer batches qualify, test the faster one. |
| Small or large rung's middle-batch LR winner is an edge and clearly beats its nearest LR | Before the two outer trials, use one reserve slot, if available, to extend that edge by ×0.5 or ×2. Select the best observed middle LR and proceed. With no slot, use the sampled winner and flag the open edge. |
| Divergence | Record the failed pair. Use the best finite middle LR for outer trials. If all middle LRs fail, stop that rung and diagnose. |
| A follow-up finishes, reserve is empty or dollar gate trips | Keep best observed finite settings under the same tie rule. Stop optional testing. Record remaining ambiguity. |

Allow at most **one optional trial per rung**. The middle-LR edge check takes precedence. No full grid is planned. Plot selected batch and Muon peak against audited compute on log axes, label each point with shape and tokens and show ties. Rungs change model size and training horizon together. Their slopes describe transfer along these three choices. A divergent point, practical tie, or unresolved edge should stay visible.

For each tranche record the baseline, prediction before launch, candidate, cost estimate, actual cost, final losses, throughput, and the triggered table row in its experiment takeaway. Before the next tranche, check cumulative spend and record the decision to proceed or stop. The separate downstream SFT and MySQL evaluation plan comes after these pretraining decisions.

## Running the reference LR and compute allocation experiments

Use the repository's locked environment from the repository root. Each training invocation submits **one** chosen comparison. Apply the decision and spending tables above between invocations. The following smoke commands use a single A10 and online W&B. The audit uses a CPU worker with the pinned training corpus. The largest scheduled run has **39,139,712 parameters** and the optional 19×384 extension has **44,119,040**.

```sh
uv run modal run -m Scaling.pretraining_scaling.reference_lr.launch --peak 0.007 --smoke
uv run modal run -m Scaling.pretraining_scaling.reference_lr.launch --peak 0.007
```

Supply the winning **13-layer peak** for every compute allocation invocation. Below, 0.007 is an example value. Omit the shape to print the audited grid, including optional endpoints. The default sample is 16 packed microbatches (262,144 input tokens). The estimate counts block projections, causal QK and attention-value products, and the projected vocabulary including recomputation. It omits optimizer, normalization, softmax and other elementwise work.

```sh
uv run modal run -m Scaling.pretraining_scaling.compute_allocation.launch --reference-lr 0.007
uv run modal run -m Scaling.pretraining_scaling.compute_allocation.launch --reference-lr 0.007 --shape 9x256 --rung c1 --smoke
uv run modal run -m Scaling.pretraining_scaling.compute_allocation.launch --reference-lr 0.007 --shape 9x256 --rung c1
```

Repeat the endpoint command for the chosen cells in the run grid. The smoke uses short WSD horizons and two validation batches to exercise the stable checkpoint, independent cooldown and uploaded charts. A full invocation advances that shape's shared path only as far as needed, then trains its cooldown in a separate directory. Repeating an invocation resumes saved work. Each cooldown's scalar history starts at the first update after its fork. Its earlier history belongs to the stable run. Both use absolute update and token coordinates.

Find the summaries on the sqlgen-data volume under `/checkpoints/pretraining_scaling/v1/compute_allocation/{shape}-lr-{reference_lr}/{rung}/verified.json`. Download the selected files to distinct local paths and compare them together. The report gives measured winners, practical ties, possible edge extensions and log–log slopes where multiple columns have bracketed winners. Once all nine scheduled endpoints are present, the report also fits the exploratory loss surface using sizes and token counts in millions. It scans positive exponents from 0.05 to 2, flags grid boundaries, and returns null for fits with no admissible coefficients. Omitted-endpoint residuals share training prefixes with other endpoints.

```sh
uv run python -m Scaling.pretraining_scaling.compute_allocation.compare path/to/first/verified.json path/to/second/verified.json path/to/third/verified.json
```

### Reading the W&B panels

Open **Compute allocation · LR {reference_lr}** in the sqlgen-pretraining-scaling project. After each full endpoint the launcher refreshes this comparison on a CPU worker. C1, C2 and C3 each get two scatter panels. Every dot represents one verified final raw SQL validation loss. The panels use measured coordinates, with no connecting lines or smoothing.

| Panel | Question to ask |
|---|---|
| SQL loss vs total parameters, within a compute budget | Which tested model size made the best use of this compute? |
| SQL loss vs cumulative input tokens, within the same budget | How many tokens did each allocation buy, and what loss did it reach? Model size also varies across these dots. For a fixed-size comparison, follow the same shape across budgets. |
| Best measured SQL loss vs target FLOPs | How much did the best observed loss improve when compute increased? Each budget appears once all three scheduled shapes have finished. The backing table records ties and open edges. |

Use the shape, achieved FLOP estimate and source run URL in each panel's table to investigate individual points. Smoke runs and stable-prefix snapshots stay outside the endpoint panels. If an upload needs retrying, refresh directly on CPU with the same reference LR.

```sh
uv run modal run -m Scaling.pretraining_scaling.compute_allocation.launch --reference-lr 0.007 --charts-only
```

Within an individual training run, track the Muon LR and raw SQL validation loss against tokens to see where cooldown starts and how loss responds. Training loss and English validation loss provide context. Throughput and peak memory remain available for cost and fit checks. The shared trainer uses its standard time-series panels here. Layerwise residual RMS and update-ratio probes belonged to the shape and initialization study. The scaling fit and its interpretation belong in the takeaway once enough endpoints exist.
