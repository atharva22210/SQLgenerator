"""Rebuild the full-stage figures offline from archived scalar logs and MySQL scores."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
GOLD = ROOT / "01_cross_tokenizer_distillation"
QWEN = ROOT / "02_qwen_distillation"
FIXED = ROOT / "03_off_policy_self_distillation"
INK, BLUE, GREEN, ORANGE = "#27394d", "#2368ac", "#00796b", "#ad4e12"


def history(path, summary, key):
    """Read one stage's cumulative input tokens and mean answer-token loss per update.

    Check both the update sequence and final input count against the matching
    run summary. A 250K pilot must never stand in for a full 2M history.
    """
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    tokens = [int(r["input_tokens"]) for r in rows]
    values = [float(r[key]) for r in rows]
    if ([int(r["update"]) for r in rows] != list(range(1, summary["updates"] + 1))
            or tokens[-1] != summary.get("input_tokens", summary.get("tokens"))
            or any(b <= a for a, b in zip([0] + tokens, tokens))
            or not all(math.isfinite(y) for y in values)):
        raise ValueError(f"Invalid or mismatched history for {path}")
    return [t / 1e6 for t in tokens], values


def plot_losses(stages, folder):
    """Plot each objective on its own scale. The smoothing window never spans runs."""
    fig, axes = plt.subplots(1, len(stages), figsize=(11, 3.9), layout="constrained")
    for ax, (title, color, path, summary, key) in zip(axes, stages, strict=True):
        x, y = history(folder / "results" / path, summary, key)
        ax.plot(x, y, lw=1, color=color, alpha=.32)
        ax.plot(x[9:], [mean(y[i-9:i+1]) for i in range(9, len(y))], lw=2.2, color=color)
        ax.set(title=title, xlim=(0, 2.01), xticks=[0, .5, 1, 1.5, 2])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Loss per answer token (nats)")
    fig.supxlabel("Millions of student input tokens in this stage")
    fig.suptitle("Each update in light color   •   Trailing 10-update mean in dark color", fontsize=12)
    fig.savefig(folder / "plots" / "training-loss.png", dpi=160)
    plt.close(fig)


def plot_scores(models, folder):
    """Show final greedy result matches by budget, keeping zero outside the main panel."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.7), sharey=True, layout="constrained")
    for ax, (budget, n) in zip(axes, [("Main", 3061), ("Low", 1343), ("Medium", 973),
                                    ("High", 745), ("Zero · separate", 576)], strict=True):
        for i, (name, color, scores) in enumerate(models):
            if budget == "Main":
                count = scores["original_3061"]["correct"]
            else:
                group = scores["by_budget"]["sql/" + budget.split()[0].lower()]
                if group["n"] != n:
                    raise ValueError(f"Unexpected {budget} denominator")
                count = round(group["correct"] * n)
            rate = 100 * count / n
            ax.bar(i, rate, color=color, width=.74, label=name)
            ax.text(i, rate + 1, f"{rate:.1f}", ha="center", fontsize=9)
        ax.set(title=f"{budget}\n{n:,} prompts", xticks=[], ylim=(0, 103))
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("MySQL result matches (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(models), frameon=False)
    fig.savefig(folder / "plots" / "execution.png", dpi=160)
    plt.close(fig)


def plot_gold():
    """Plot the historical three-budget screen on its own 576-prompt groups."""
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    for offset, name, file, color in [(-.17, "Starting 50M model", "baseline", BLUE),
                                      (.17, "After GOLD", "full", ORANGE)]:
        scores = json.loads((GOLD / "results" / f"{file}-greedy-results.json").read_text())["metrics"]
        groups = [scores[f"sql/{b}"] for b in ("zero", "low", "high")]
        if any(g["n"] != 576 for g in groups):
            raise ValueError("Expected the historical evaluation panel")
        rates = [100 * g["sql_execution_accuracy"] for g in groups]
        bars = ax.bar([i + offset for i in range(3)], rates, .32, color=color, label=name)
        # Dots make the three zero scores visible at the baseline.
        ax.scatter([i + offset for i in range(3)], rates, color=color, clip_on=False, zorder=4)
        ax.bar_label(bars, fmt="%.1f%%", padding=5, color=color)
    ax.set_xticks(range(3), ["Zero", "Low", "High"])
    ax.set(ylim=(0, 86), ylabel="MySQL result matches (%)",
           title="Historical cross-tokenizer study · 576 prompts per group")
    ax.legend(ncol=2, frameon=False, loc="upper center")
    fig.savefig(GOLD / "plots" / "execution.png", dpi=160)
    plt.close(fig)


def main():
    """Join each saved history to its corresponding endpoint by run name."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b1bcc6", "text.color": INK, "axes.titleweight": "bold"})
    plot_gold()
    series = json.loads((QWEN / "results" / "full-series-results.json").read_text())
    stages = []
    models = [("Original Qwen", INK, series["evaluation"]["qwen-coder-05b-original-full-sft-v1"]["scores"])]
    for suffix, title, color in [("off-policy-forward", "Fixed · forward KL", BLUE),
                                 ("on-policy-forward", "On-policy · forward KL", GREEN),
                                 ("on-policy-reverse", "On-policy · reverse KL", ORANGE)]:
        run = f"qwen-common-teacher-{suffix}-2m-v1"
        stages.append((title, color, run + ".csv", series["training"][run], suffix.split("-")[-1] + "_kl"))
        models.append((title, color, series["evaluation"][run]["scores"]))
    plot_losses(stages, QWEN)
    plot_scores(models, QWEN)

    kl = json.loads((FIXED / "results" / "fixed-forward-full-comparison.json").read_text())
    ce = json.loads((FIXED / "results" / "fixed-cross-entropy-results.json").read_text())
    if kl["before"] != ce["before"] or kl["dataset"]["dataset_sha256"] != ce["training"]["dataset_sha256"]:
        raise ValueError("The two fixed runs need the same baseline and verified dataset")
    plot_losses([("Forward KL", BLUE, "forward-kl.csv", kl["training"], "forward_kl"),
                 ("Cross-entropy", GREEN, "cross-entropy.csv", ce["training"], "cross_entropy")], FIXED)
    plot_scores([("50M SFT", INK, ce["before"]), ("Forward KL", BLUE, kl["after"]),
                 ("Verified cross-entropy", GREEN, ce["after"])], FIXED)


if __name__ == "__main__":
    main()
