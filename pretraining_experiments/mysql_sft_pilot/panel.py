"""Build deterministic SFT splits from raw MySQL text, independent of Qwen IDs."""
import hashlib
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

SEED = 419
# Eight examples per difficulty give rare categories a visible denominator.
PER_GROUP = 8


def schema(context, normalize=True):
    """Canonicalize the DDL only so changing inserted records cannot cross splits."""
    creates = [node.sql(dialect="mysql", normalize=normalize) for node in
               sqlglot.parse(context, read="mysql") if isinstance(node, exp.Create)]
    if not creates:
        raise ValueError("Missing DDL")
    return "; ".join(sorted(creates))


# Question/reference review excluded ambiguous targets, extra filters and missing filters.
REVIEW_EXCLUDED = {59618, 23561, 39100, 32435, 11489, 57056, 27173, 5537, 51040, 45988, 3876, 18252, 22103}


def build(path: Path, excluded=REVIEW_EXCLUDED):
    """Return train/debug/dev rows plus eligible difficulty counts for weighting."""
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(SEED)
    rng.shuffle(rows)
    groups = Counter()
    dev, debug, train = [], [], []
    seen = set()
    skip = set(excluded)
    for row in rows:
        context = row["sql_context"]
        if "INSERT INTO" not in context.upper() or not row["result_row_count"]:
            continue
        ddl = schema(context)
        key = hashlib.sha256(ddl.encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        group = row["sql_complexity"]
        groups[group] += 1
        if row["source_index"] in skip:
            continue
        if sum(r["group"] == group for r in dev) < PER_GROUP:
            split = dev
        elif group == "basic SQL" and len(debug) < 32:
            split = debug
        elif len(train) < 2000:
            split = train
        else:
            continue
        # Case can matter to MySQL table lookup. Normalize only the split key.
        original = schema(context, normalize=False)
        prompt = f"Schema:\n{original}\n\nQuestion:\n{row['sql_prompt'].strip()}\n<sql>\n"
        split.append(dict(index=row["source_index"], group=group, prompt=prompt,
                          reference=row["sql"].strip(), context=context, schema_key=key))
    if len(dev) != 7 * PER_GROUP or len(debug) != 32 or len(train) != 2000:
        raise ValueError("Insufficient eligible examples")
    return dict(dev=dev, debug=debug, train=train, population=dict(groups))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panel = build(args.parquet)
    with args.output.open("x") as out:
        json.dump(panel, out)
