"""Rebuild the local figures from the saved JSONs with Matplotlib 3.10.8."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
BLUE, RED, GREEN = "#1665a8", "#c34a20", "#087968"


def read_run(file):
    return json.loads((ROOT / "results" / file).read_text())


def training_plot(run, title, color, file):
    """Show every update at its cumulative non-padding student token count."""
    history = run["training"]["history"]
    x = [row["data/input_tokens"] / 1000 for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, layout="constrained")
    fig.suptitle(title, weight="bold", fontsize=17)
    for ax, key, label in zip(axes.flat, ["train/loss", "train/lr", "train/grad_norm", "data/truncated"],
                              ["Forward KL · nats per answer token", "Learning rate × 10⁴",
                               "Gradient norm before clipping", "Rollouts hitting the cap · per 64"], strict=True):
        y = [r[key] for r in history]
        ax.set_title(label, loc="left", weight="bold")
        if key == "data/truncated":
            ax.bar(x, y, color=color, width=8)
            ax.set_yticks(range(max(y) + 1))
        elif key == "train/lr":
            ax.plot(x, [v * 10000 for v in y], color=color, lw=2.2)
        else:
            ax.plot(x, y, color=color, alpha=.45, marker=".", lw=1, label="Each update")
            # Only draw complete windows. A mean here weights updates equally.
            ax.plot(x[4:], [mean(y[i-4:i+1]) for i in range(4, len(y))],
                    color=color, lw=2.3, label="Trailing 5 updates")
            ax.legend(frameon=False, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, max(x) * 1.03)
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel("Student input tokens (thousands)")
    fig.savefig(ROOT / "plots" / file, dpi=160)
    plt.close(fig)


def held_out(screen, full, ce):
    """Plot separate endpoint measurements relative to the shared initial model."""
    runs = [screen["after"], full["after"], ce["after"]]
    baseline = full["before"]
    labels = ["Main", "Low", "Medium", "High", "Zero (separate)"]

    def scores(data):
        return [data["original_3061"]["correct"] / 3061] + [
            data["by_budget"]["sql/" + b]["correct"] for b in ("low", "medium", "high", "zero")]

    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    for offset, run, color, name in zip([.23, 0, -.23], runs, [BLUE, RED, GREEN],
                                       ["250K forward KL", "2M forward KL", "2M verified cross-entropy"], strict=True):
        delta = [100 * (a - b) for a, b in zip(scores(run), scores(baseline), strict=True)]
        bars = ax.barh([4-i+offset for i in range(5)], delta, height=.19, label=name, color=color)
        ax.bar_label(bars, fmt="%+.2f", padding=5, fontsize=9)
    ax.set_yticks(range(5), labels[::-1])
    ax.axvline(0, color="#444", lw=.9)
    ax.set_xlim(-3.6, 5.7)
    ax.set_xlabel("Change in MySQL accuracy from the original SFT checkpoint (percentage points)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.11), ncol=3, frameon=False)
    fig.suptitle("Held-out SQL accuracy at the end of each run", fontsize=17, weight="bold")
    fig.savefig(ROOT / "plots" / "accuracy.png", dpi=160)
    plt.close(fig)


def plot_diagnostics():
    """Compare independent endpoints and count paired flips against the same SFT baseline."""
    probe = read_run("sqlgen-probe.json")
    paired = read_run("sqlgen-coverage.json")["paired"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for offset, split, label, color in [(-.18, "train", "Original train panel", BLUE), (.18, "val", "Held out", GREEN)]:
        values = [row[split]["kl"] for row in probe.values()]
        bars = left.bar([i + offset for i in range(4)], values, .36, color=color, label=label)
        left.bar_label(bars, fmt="%.4f", fontsize=9)
    left.set_xticks(range(4), ["SFT", "250K", "2M", "Wide 2M"])
    left.set_ylim(0, .039)
    left.legend(ncol=2, frameon=False)
    left.set_title("Forward KL per fixed answer token (nats)")
    budgets = ["zero", "low", "medium", "high"]
    for offset, rows, color, label in zip([-.26, 0, .26], paired.values(), [BLUE, RED, GREEN], ["250K", "2M", "Wide 2M"], strict=True):
        net = [sum(-1 if r["lost"] else 1 for r in rows if r["budget"] == b) for b in budgets]
        bars = right.bar([i + offset for i in range(4)], net, .25, color=color, label=label)
        right.bar_label(bars, fmt="%+d", padding=2)
    right.axhline(0, color="#444", lw=.8)
    right.set_xticks(range(4), budgets)
    right.set_ylim(-41, 36)
    right.legend(ncol=3, frameon=False)
    right.set_title("Net change in correct answers vs SFT")
    fig.savefig(ROOT / "plots" / "diagnostics.png", dpi=160)
    plt.close(fig)

def overview(short, long, wide, verified):
    """Separate sampled training pilots from greedy held-out checkpoint comparisons."""
    pilot = read_run("hint-pilot-128-summary.json")["execution"]
    cuts = read_run("continuation-12-summary.json")["recovery"]["by_cut"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for sign, key, label, color in [(1, "rescued", "Fixed", GREEN), (-1, "regressed", "Broke", RED)]:
        values = [sign * pilot[k]["all"][key] for k in ("schema", "operations", "skeleton")]
        bars = left.barh([2, 1, 0], values, color=color, height=.48, label=label)
        left.bar_label(bars, labels=[str(abs(x)) for x in values], padding=4)
    left.set_yticks([2, 1, 0], ["Pruned schema", "Operations", "Masked skeleton"])
    left.axvline(0, color="#555", lw=.8)
    left.set(xlim=(-25, 15), ylim=(-.5, 3), xticks=[], xlabel="Questions changed vs ordinary prompt (128 total)")
    left.legend(ncol=2, frameon=False, loc="upper left")
    left.set_title("Can a hint improve a fresh answer?", weight="bold")
    for dx, key, name, color in [(-.18, "ordinary", "Full schema", BLUE), (.18, "schema", "Pruned schema", GREEN)]:
        counts = [cuts[k][key]["any_sql"] for k in ("25", "50", "75")]
        bars = right.bar([i + dx for i in range(3)], counts, .36, color=color, label=name)
        right.bar_label(bars, fmt="%d/12", padding=3)
    right.set_xticks(range(3), ["25%", "50%", "75%"])
    right.set(ylim=(0, 4.4), yticks=range(4), xlabel="Share of original SQL kept", ylabel="Prefixes solved at least once in 8 tries")
    right.legend(ncol=2, frameon=False)
    right.set_title("Can it finish a failed query?", weight="bold")
    fig.savefig(ROOT / "plots" / "teacher-checks.png", dpi=160)
    plt.close(fig)

    # Only the fixed-data pair shares verified answers. All rows share the judge.
    runs = [verified["before"], short["after"], long["after"], wide["after"],
            verified["prior_forward_kl"], verified["after"]]
    names = ["SFT baseline", "On-policy KL · 250K", "On-policy KL · 2M capped",
             "On-policy KL · 2M wider", "Fixed forward KL · 2M", "Verified cross-entropy · 2M"]
    counts = [run["original_3061"]["correct"] for run in runs]
    scores = [100 * n / 3061 for n in counts]
    fig, ax = plt.subplots(figsize=(10, 4.1), layout="constrained")
    ax.axvline(scores[0], color="#687786", ls="--", lw=1)
    for y, value, count in zip(range(6), scores, counts, strict=True):
        color = "#485666" if y == 0 else GREEN if value > scores[0] else RED
        ax.plot([scores[0], value], [y, y], color=color, lw=2)
        ax.scatter(value, y, color=color, s=60, zorder=3)
        ax.text(64.2, y, f"{value:.2f}%   ({count:,})", va="center")
    ax.set_yticks(range(6), names)
    ax.set(xlim=(56.8, 66), ylim=(5.6, -.6), xticks=range(57, 65),
           xlabel="Greedy MySQL result matches (%)", title="Held-out accuracy on the same 3,061 questions")
    fig.savefig(ROOT / "plots" / "checkpoint-accuracy.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#aabbcc"})
    short = read_run("forward-kl-screen.json")
    long = read_run("forward-kl-2m.json")
    verified = json.loads((ROOT.parent / "03_off_policy_self_distillation" / "results" / "fixed-cross-entropy-results.json").read_text())
    training_plot(short, "250K forward KL   /   22 updates", BLUE, "training-250k.png")
    training_plot(long, "2M forward KL   /   172 updates", RED, "training-2m.png")
    held_out(short, long, verified)
    training_plot(read_run("forward-kl-wide.json"), "Wider pool   /   171 updates", GREEN, "training-wide.png")
    plot_diagnostics()
    overview(short, long, read_run("forward-kl-wide.json"), verified)
