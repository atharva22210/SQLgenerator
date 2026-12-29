"""Replay the two archived inputs locally, including an interrupted transfer."""

import json
import math
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from .dashboard import DEFAULT, build, read_updates, series


def verify(output, expected):
    """Check the actual chart data and TensorBoard events against archived rows."""
    curves = series(expected)
    steps = [r["optimizer_update"] for r in expected]
    events = EventAccumulator(str(output / "tensorboard"), size_guidance={"scalars": 0})
    events.Reload()
    assert set(events.Tags()["scalars"]) == set(curves)
    for name, values in curves.items():
        points = events.Scalars(name)
        assert [pt.step for pt in points] == steps
        # TensorBoard stores these scalar summaries in single precision.
        assert all(math.isclose(pt.value, v, rel_tol=1e-6)
                   for pt, v in zip(points, values, strict=True))

    html = (output / "dashboard.html").read_text()
    plots = [json.JSONDecoder().raw_decode(html[m.end():])[0]
             for m in re.finditer(r'Plotly\.newPlot\(\s*"[^"]+",\s*(?=\[)', html)]
    bars, lines = plots
    assert [round(b["y"][1], 1) for b in bars] == [43.6, 51.2, 46.0]
    assert len(lines) == 4
    for line in lines:
        assert line["x"] == steps and line["y"] == curves[line["name"]]


if __name__ == "__main__":
    history = DEFAULT / "history.jsonl"
    profile = DEFAULT / "goldilocks-metrics.json"
    rows = read_updates(history)
    assert len(rows) == 54 and rows[-1]["input_tokens"] == 4_003_506
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "partial.jsonl"
        output = Path(tmp) / "report"
        first = history.read_text().splitlines(keepends=True)[:27]
        snapshot.write_text("".join(first))
        build(snapshot, output, profile)
        verify(output, rows[:27])
        # A partial JSON record must not displace the last good dashboard.
        with snapshot.open("a") as f:
            f.write('{"optimizer_update":')
        try:
            build(snapshot, output, profile)
        except json.JSONDecodeError:
            verify(output, rows[:27])
        else:
            raise AssertionError("Accepted interrupted transfer")
        snapshot.write_text("".join(first) + history.read_text())
        for _ in range(2):
            build(snapshot, output, profile)
            verify(output, rows)
    build(history, DEFAULT / "report", profile)
    verify(DEFAULT / "report", rows)
    print("Verified both outputs after partial, interrupted, resumed and repeated imports.")
