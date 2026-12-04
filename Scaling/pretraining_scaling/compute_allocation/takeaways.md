# Finding the best compute allocation

Across the completed 12 endpoints, the best tested allocations used 9.46, 8.95 and 9.29 tokens per parameter. The first 11 endpoints told a different story at C2. Keeping that interim result makes it possible to check a prediction against the twelfth run.

## Question

At a given training compute allowance, which tested parameter count N and input-token budget D minimize held-out SQL loss? How does their ratio N/D vary across allowances?

## Prediction

Before the C3 extension we predicted that 9×256 would retain its lead, with a rough 4×128 loss estimate of 0.64 (0.63724 by repeating the previous absolute loss improvement).

## Controlled settings

Single seed 1, 32,768 input tokens per update, SQL40 masked packing, 32,768 vocabulary, tied embedding counted once, 13-layer reference Muon peak 0.0135873244 with inverse-square-root depth transfer. Final raw SQL cross-entropy evaluated after 15% WSD cooldown. Compute counts estimated operations over sampled packed lengths. [Training and FLOP conventions](../README.md)

## First 11 endpoints

| Compute (FLOPs) | Shape | Parameters | Input tokens | N/D | D/N | Final SQL loss |
|---|---|---:|---:|---:|---:|---:|
| 2.0e+15 | [3x128](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/f9a0691c30d844ddb9a8b900e23a8276) | 4,748,544 | 49,315,840 | 0.0963 | 10.39 | 0.915009 |
| 2.0e+15 | [4x128](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/b37d1053d1924192bbd13f6ae48d9d60) | 4,933,248 | 46,661,632 | 0.1057 | 9.46 | 0.892536 |
| 2.0e+15 | [9x256](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/adf065c416ac498db86a89e32b694c62) | 15,030,144 | 15,499,264 | 0.9697 | 1.03 | 1.394992 |
| 2.0e+15 | [13x384](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/d57f5bd2673040c08ff00f492233c430) | 34,160,384 | 7,208,960 | 4.7386 | 0.21 | 1.982772 |
| 6.0e+15 | [4x128](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/ce2d14cde8174e7a8aef6c6fbf1d939f) | 4,933,248 | 139,952,128 | 0.0352 | 28.37 | 0.764893 |
| 6.0e+15 | [9x256](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/f7f2f141feb140a2a57a14b325f57e2f) | 15,030,144 | 46,530,560 | 0.3230 | 3.10 | 0.737219 |
| 6.0e+15 | [13x384](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/3a65692a60dd4f0881c36bdf0438eb74) | 34,160,384 | 21,594,112 | 1.5819 | 0.63 | 0.976714 |
| 1.8e+16 | [4x128](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/50f7618803504cfc9fa3ab45a538a74e) | 4,933,248 | 419,823,616 | 0.0118 | 85.10 | 0.719371 |
| 1.8e+16 | [9x256](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/a48d37fc0f9b42e6a3974d18598c10a7) | 15,030,144 | 139,558,912 | 0.1077 | 9.29 | 0.608489 |
| 1.8e+16 | [13x384](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/3859e5a7c1f9452e819e4db404056f1d) | 34,160,384 | 64,782,336 | 0.5273 | 1.90 | 0.628953 |
| 1.8e+16 | [16x384](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/247d282dd4bf47ada6ffdbfe01920027) | 39,139,712 | 56,459,264 | 0.6932 | 1.44 | 0.641292 |

## Explanation

- C1 selected 4x128 by measured loss (bracketed). N/D = 0.1057, or 9.46 tokens per parameter. Shapes within 0.002 nats: 4x128.
- C2 selected 9x256 by measured loss (bracketed). N/D = 0.3230, or 3.10 tokens per parameter. Shapes within 0.002 nats: 9x256.
- C3 selected 9x256 by measured loss (bracketed). N/D = 0.1077, or 9.29 tokens per parameter. Shapes within 0.002 nats: 9x256.

The C3 extension measured 0.719371, versus 0.608489 for 9×256. Their loss difference (4×128 minus 9×256) was +0.110882 nats per target.

Least-squares fits to the 3 bracketed discrete winners, with c = C/(2×10¹⁵ FLOPs), give N ≈ 5.940M × c^0.507 and D ≈ 38.838M × c^0.499. Their fitted ratio is N/D ≈ 0.1529 × c^0.008. The normalizations are fitted intercepts.

Across 11 endpoints, the exploratory loss surface (N and D in millions) was L ≈ 0.01547 + 0.935/N^0.2674 + 8.934/D^0.8648. Exponent at search boundary: False. Leave-one-endpoint-out RMSE was 0.2874 nats over 11 admissible omitted-point fits.

## Limitations

These are local trends across three allowances and a discrete shape grid. A winning shape can stay unchanged as the underlying optimum moves between measured sizes. The practical tie tolerance is a decision rule. Single-seed results supply no estimate of seed variation. Checkpoints share stable training prefixes, including in omitted-endpoint fits.

## Decision after 11 endpoints

The first C2 fit put its minimum at 9.29M parameters, between the tested sizes of 4.93M and 15.03M. Testing the log midpoint of that gap would check the apparent allocation change directly.

## C2 midpoint follow-up · 12 verified endpoints

The earlier sections record the original 11-endpoint fit. The new 6×192 candidate has 8,782,848 parameters, 4 query heads and 2 KV heads of width 48. It reached **0.727099** raw SQL loss at 78,643,200 tokens, improving on 9×256 by 0.010119. The old C2 quadratic predicted 0.699871 at this exact size, an optimistic error of 0.027228. It correctly predicted which side of the old winner to explore. [Verified C2 run](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/0d6f5c9261e74605b1a2bf1880eb1bbf)

| Budget | Best measured N / D (millions) | Measured D/N | Local quadratic N / estimated D (millions) | Estimated D/N |
|---|---:|---:|---:|---:|
| C1 | 4.93 / 46.66 | 9.46 | 6.71 / 34.48 | 5.14 |
| C2 | 8.78 / 78.64 | 8.95 | 10.15 / 68.35 | 6.74 |
| C3 | 15.03 / 139.56 | 9.29 | 18.67 / 114.44 | 6.13 |

### From compute to model size, tokens and loss

Let $c=C/(2\times10^{15}\text{ FLOPs})$. The measured budgets correspond to $c=1,3,9$. Let $N_M$ count total trainable parameters in millions and $D_M$ count input tokens in millions. A star denotes the best measured allocation at a budget. Log–log fits to those three allocations give

$$
N_{M,*}(c)\approx 4.966\,c^{0.5070},
\qquad
D_{M,*}(c)\approx 46.262\,c^{0.4986}.
$$

Dividing the fits gives $D_*/N_*\approx 9.316\,c^{-0.0084}$ tokens per parameter, or $N_*/D_*\approx 0.1073\,c^{0.0084}$. For planning within this range, $D\approx 9N$ is a useful approximation. Once a concrete architecture is chosen, its audited cost $F$ in FLOPs per input token and batch $B$ in tokens per update set the launch budget: $D=B\,\mathrm{round}(C/(FB))$.

The following fits give final validation cross-entropy in nats per target at the SQL-winning allocations. The tuned column uses the peak selected by SQL loss at 32K batch. Its English values describe those same checkpoints.

| Validation corpus | Original depth-transfer recipe | After Muon LR tuning |
|---|---|---|
| SQL | $L(c)\approx 0.8885\,c^{-0.1744}$ | $L(c)\approx 0.8859\,c^{-0.1899}$ |
| English | $L(c)\approx 4.886\,c^{-0.0724}$ | $L(c)\approx 4.904\,c^{-0.0795}$ |

To plan from a target SQL loss $\ell$ using a curve $L(c)=k\,c^{-p}$, solve $C\approx 2\times10^{15}(k/\ell)^{1/p}$ FLOPs. For example, the original curve gives roughly $5.4\times10^{16}$ FLOPs for $\ell=0.50$, about three times the highest measured budget. With three equally spaced log budgets the end budgets determine the slope; the C2 midpoint tests how closely the intermediate observation follows it. [Measured endpoints](../measurements.csv)

Using the winner and its immediate neighbors in log parameter count, the three quadratic vertices instead give **N ≈ 6.492M c^0.466** and **D ≈ 35.466M c^0.546**. D at a vertex comes from linear interpolation of audited FLOPs per token between surrounding sizes. The C2 vertex predicts 0.725524, only 0.001576 below the measured 6×192 loss. The C1 vertex predicts 0.807380 against a best measurement of 0.892536, with a large untested gap on the right. Prefer the measured ratio for a starting recipe and treat the continuous optimum as uncertain.

Across all 12 endpoints the exploratory surface is L ≈ 0.01481 + 0.9326/N^0.2674 + 8.9458/D^0.8648 (N and D in millions). Leave-one-endpoint-out RMSE is 0.2740 nats. All results use a single seed.

## Why the estimated ratio depends on the fit

![Solid circles are evaluated shapes; open diamonds mark local quadratic minima at each compute budget](../figures/quadratic_minima.png)

The parabola uses x = ln N and fits loss = p₀ + p₁x + p₂x² to the local winner and its neighbors. A positive p₂ and an interior vertex give N* = exp(−p₁/(2p₂)). Three distinct sizes determine the quadratic exactly. The original C2 fit illustrates what can go wrong: it correctly suggested exploring the middle, yet its predicted loss missed the observed midpoint by 0.02723. A practical design rule can use the observed winners while the fitted vertices describe uncertainty between sizes. [Measured endpoint panels](https://forge.coreweave.com/wandb/dkbsingh7-iit-delhi/sqlgen-pretraining-scaling/runs/alloc-v1-0.013587324409735148)

The loss surface answers a broader question than the best-loss curve. It accepts any size and token count, including a large model starved of tokens. To check it, hide one endpoint, refit on the others, predict the hidden loss, and repeat. RMSE squares those errors before averaging. In the 11-point study, hiding the undertrained 13×384 C1 endpoint gave a prediction of 2.910 against 1.983 measured. That single miss accounted for about 95% of the squared error. Hiding 16×384 at C3 gave 0.638 against 0.641. A single aggregate error therefore gives a poor account of where the surface predicts well.

A sensitivity check fitted squared errors in log loss, constrained positive amplitudes, and allowed a nonnegative floor below the smallest training loss. A proposed floor of 1–2 nats was incompatible with measured SQL loss below 0.61. The following errors are in ordinary SQL loss units after transforming the predictions back.

| Log-loss fit | Training domain | Leave-one-out RMSE, all 12 | RMSE on seven endpoints with D/N ≥ 2 |
|---|---|---:|---:|
| Separate size and token exponents | All endpoints | 0.227 | 0.029 |
| Shared exponent | All endpoints | 0.225 | 0.028 |
| Shared exponent | D/N ≥ 2 | — | 0.014 |

Restricting the range helped more than tying the exponents. The cutoff was explored after inspecting errors, so 0.014 needs a prospective test. Tying the exponents also implies a constant optimal D/N under C ∝ ND; this assumption cannot independently validate a constant ratio. Retain the five low-ratio observations as evidence of the cost of allocating too much compute to size.

## Next experiment

The observed three-point ratio supplies a candidate recipe for an unseen compute allowance. Freeze a numerical prediction before training, report SQL and English loss, then compare SFT execution accuracy with an existing checkpoint. Selectively retuning the measured winners has already changed the SQL best-loss exponent from −0.174 to −0.190. Both curves should remain visible when scoring the next prediction. [Scaling curves](../README.md#scaling-curves-and-what-the-dots-support)
