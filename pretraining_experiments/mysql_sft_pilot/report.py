"""Summarize paired MySQL judgments, including the stratified population estimate."""
from collections import Counter
import json
from pathlib import Path
import sys


def summarize(rows, population):
    """Return counts and accuracy weighted by eligible schema counts per difficulty."""
    n = Counter(r["group"] for r in rows)
    wins = Counter(r["group"] for r in rows if r["correct"])
    return dict(total=len(rows), correct=sum(wins.values()), runnable=sum(r["runnable"] for r in rows),
                closed=sum(r["stop_reason"] == "closing_tag" for r in rows),
                weighted=sum(population[g] * wins[g] / n[g] for g in n) / sum(population[g] for g in n),
                groups={g: [wins[g], n[g]] for g in sorted(n)})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    population = json.loads((root / "final-panel.json").read_text())["population"]
    for path in sorted(root.glob("*-scored.json")):
        rows = json.loads(path.read_text())
        for split in sorted(set(r["split"] for r in rows)):
            print(path.stem, split, summarize([r for r in rows if r["split"] == split], population))
