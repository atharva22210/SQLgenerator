"""Regenerate the offline report figures from the checked-in scalar measurements."""

from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
COLORS = {"A": "#0072B2", "B": "#007F65", "C": "#B85400"}


def save_svg(fig, path):
    """Write a stable SVG without Matplotlib's trailing path whitespace."""
    fig.savefig(path, metadata={"Date": None})
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))


def plot_mixtures(directory):
    """Plot only measured validation points against cumulative input tokens."""
    points = defaultdict(list)
    with (directory / "training_metrics.csv").open() as source:
        for row in csv.DictReader(source):
            if row["validation_loss"]:
                x = int(row["non_padding_tokens"]) / 1_000_000
                points[row["mixture"]].append((x, float(row["validation_loss"])))
    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    for mixture, marker, style in (("A", "o", "--"), ("B", "s", "-"), ("C", "^", "-.")):
        tokens, loss = zip(*points[mixture], strict=True)
        ax.plot(tokens, loss, marker=marker, linestyle=style,
                color=COLORS[mixture], label=f"Mixture {mixture}")
    ax.set(yscale="log", xlabel="Processed input tokens (millions)",
           ylabel="Assistant-token validation loss (log scale)",
           title="SQL validation loss across data mixtures")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    save_svg(fig, directory / "validation_loss.svg")
    plt.close(fig)


def plot_screen(directory):
    """Compare every optimizer recipe at its common screening endpoint."""
    with (directory / "screen_results.csv").open() as source:
        rows = list(csv.DictReader(source))
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    candidates = [row["candidate"] for row in rows]
    loss = [float(row["validation_loss"]) for row in rows]
    colors = {"AdamW": "#0072B2", "Muon": "#B85400"}
    for optimizer, color in colors.items():
        indices = [index for index, row in enumerate(rows) if row["optimizer"] == optimizer]
        ax.bar(indices, [loss[index] for index in indices], color=color, label=optimizer)
    ax.set(xticks=range(len(rows)), xticklabels=candidates, ylim=(0, 1.2),
           xlabel="Candidate (settings in the table)", ylabel="Assistant-token validation loss",
           title="Hyperparameter screen at 8.192M input tokens")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    save_svg(fig, directory / "screen_loss.svg")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"svg.hashsalt": "sqlgen-qwen-sft", "svg.fonttype": "none"})
    plot_mixtures(ROOT / "mixture_comparison")
    plot_screen(ROOT / "hyperparameter_search")
