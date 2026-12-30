"""Build offline charts from a completed local copy of one run's logs."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

BUDGETS = ("zero", "low", "medium", "high")
COLORS = ("#146c72", "#ce6824", "#5064ad", "#933962")
DEFAULT = Path("artifacts/rl-dashboard")


def read_updates(path):
    """Read one JSONL snapshot, returning one row per optimizer update in order.

    The first update may be mid-run. A repeated download is harmless, but a
    different value at the same step needs a fresh, authoritative snapshot.
    """
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        step = row["optimizer_update"]
        if type(step) is not int or step < 0:
            raise ValueError("Expected a non-negative integer optimizer_update")
        if step in rows and rows[step] != row:
            raise ValueError(f"Conflicting records for update {step}")
        rows[step] = row
    steps = sorted(rows)
    if not steps or steps[-1] - steps[0] + 1 != len(steps):
        raise ValueError("Empty history or missing updates")
    return [rows[step] for step in steps]


def series(rows):
    """Return named scalar curves from complete numeric columns of ordered rows."""
    names = set.intersection(*(set(row) for row in rows)) - {"optimizer_update"}
    curves = {}
    for name in sorted(names):
        values = [row[name] for row in rows]
        if all(type(value) in (float, int) for value in values):
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Non-finite {name}")
            curves[name] = values
    return curves


def validation_scores(report):
    """Convert saved SFT-1 validation fractions into percentages in budget order."""
    groups = [report["profiles"]["validation"][b]["overall"] for b in BUDGETS]
    return {
        "First answer (greedy)": [100 * g["greedy_accuracy"] for g in groups],
        "Pass@8": [100 * g["pass_at_k"]["8"] for g in groups],
        "Mixed groups": [g["mixed_reward_percentage"] for g in groups],
    }


def build(history, output, profile=None, *, preferred=None):
    """Render a JSONL training history and optional SFT-1 profile into output.

    Use a separate directory per run. Rebuilding replaces the derived files
    only after both finish, so an incomplete download leaves the old view intact.
    Preferred names select up to four complete columns for the HTML view.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from torch.utils.tensorboard import SummaryWriter

    rows = read_updates(history)
    steps = [r["optimizer_update"] for r in rows]
    curves = series(rows)
    if not curves:
        raise ValueError("No complete numeric metric columns")
    panels = []
    if profile:
        scores = validation_scores(json.loads(profile.read_text()))
        bars = go.Figure()
        for i, (name, values) in enumerate(scores.items()):
            bars.add_bar(name=name, x=BUDGETS, y=values, marker_color=COLORS[i],
                         texttemplate="%{y:.1f}%", textposition="outside")
        bars.update_layout(title="SFT-1 · SQL validation by thinking budget",
                           yaxis=dict(range=[0, max(max(v) for v in scores.values()) + 12], ticksuffix="%"),
                           legend=dict(orientation="h", y=-.15), height=420)
        panels.append(bars)

    # Keep the first view small. TensorBoard receives all complete scalar columns.
    if preferred is None:
        preferred = ("loss", "learning_rate", "raw_gradient_norm", "input_tokens_per_second")
    names = [n for n in preferred if n in curves][:4] or list(curves)[:4]
    lines = make_subplots(rows=2, cols=2, subplot_titles=[n.replace("_", " ").title() for n in names])
    for i, name in enumerate(names):
        lines.add_scatter(x=steps, y=curves[name], name=name, mode="lines+markers",
                          marker_size=4, line_color=COLORS[i], row=i//2+1, col=i%2+1)
    lines.update_xaxes(title_text="Optimizer update")
    label = "SFT-3 · segment 8" if history.resolve() == (DEFAULT / "history.jsonl").resolve() else history.stem
    lines.update_layout(title=f"Training history · {label}",
                        showlegend=False, height=660, margin_t=100)
    panels.append(lines)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        with SummaryWriter(str(folder)) as writer:
            for tag, values in curves.items():
                for step, value in zip(steps, values, strict=True):
                    writer.add_scalar(tag, value, step)
        html = ['<!doctype html><meta charset="utf-8"><title>SQL training dashboard</title>',
                '<style>body{max-width:1120px;margin:30px auto;background:#edf2f5}</style>']
        for i, panel in enumerate(panels):
            panel.update_layout(template="plotly_white", font_family="Arial", font_color="#203548")
            html.append(panel.to_html(full_html=False, include_plotlyjs=(i == 0)))
        page = folder / "dashboard.html"
        page.write_text("\n".join(html))
        events = output / "tensorboard"
        events.mkdir(exist_ok=True)
        # One stable filename prevents re-importing earlier updates after a restart.
        next(folder.glob("events.out.*")).replace(events / "events.out.tfevents.snapshot")
        page.replace(output / page.name)
    return len(rows), len(curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=DEFAULT / "history.jsonl")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT / "report")
    args = parser.parse_args()
    print("Updates and scalar curves:", build(args.history, args.output, args.profile))
