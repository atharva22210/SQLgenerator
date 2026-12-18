"""Measurements for paired generations and frozen-model next-token scoring."""

from collections import Counter, defaultdict
from math import fsum

from .hints import CONDITIONS

BUDGETS = ("zero", "low", "medium", "high")
EOS = 0


def response_regions(tokenizer, ids):
    """Label one exact rollout token by token using the native tokenizer.

    The budget marker can span multiple tokens. Thinking and SQL tags are
    recognized even when a rollout is truncated. Text outside identifiable
    blocks is reported separately so malformed rollouts stay in the panel.
    """
    markers = {}
    for budget in BUDGETS:
        text = f"<budget>{budget}</budget>"
        markers[tuple(tokenizer.encode(text, add_special_tokens=False).ids)] = ("budget", None)
    for text, region, following in (
        ("<think>", "think_open", "thinking"), ("</think>", "think_close", None),
        ("<sql>", "sql_open", "sql"), ("</sql>", "sql_close", None),
    ):
        markers[tuple(tokenizer.encode(text, add_special_tokens=False).ids)] = (region, following)
    result = []
    section = None
    i = 0
    while i < len(ids):
        if ids[i] == EOS:
            result.append("eos")
            i += 1
            continue
        for marker, (label, subsequent) in markers.items():
            if tuple(ids[i:i + len(marker)]) == marker:
                result.extend([label] * len(marker))
                section = subsequent
                i += len(marker)
                break
        else:
            # Keep in-block whitespace in the block's training distribution.
            text = tokenizer.decode([ids[i]], skip_special_tokens=False)
            result.append(section or ("whitespace" if text.isspace() else "other"))
            i += 1
    return result


def predictor_slice(prompt_length, answer_length):
    """Slice the time axis where each hidden state predicts one response ID."""
    # The final prompt token predicts response[0]. The final response hidden
    # state predicts a token beyond this rollout and is outside its loss mask.
    return slice(prompt_length - 1, prompt_length - 1 + answer_length)


def execution_metrics(scored):
    """Count paired SQL gains and losses and report response constraints by budget."""
    indexed = {name: {row["id"]: row for row in scored[name]} for name in CONDITIONS}
    ordinary = indexed["ordinary"]
    if any(rows.keys() != ordinary.keys() or len(rows) != len(scored[name])
           for name, rows in indexed.items()):
        raise ValueError("Expected one scored generation per condition on the same panel")

    def correct(row):
        return bool(row["verdict"].get("equal"))

    result = {}
    for name, rows in indexed.items():
        groups = defaultdict(Counter)
        for key, row in rows.items():
            passed = correct(row)
            old_passed = correct(ordinary[key])
            for budget in ("all", row["budget"]):
                count = groups[budget]
                count.update(dict(
                    prompts=1, sql_correct=passed, rescued=passed and not old_passed,
                    regressed=old_passed and not passed, accepted=row["outcome"] == "accepted",
                    format_adherent=row["quality"]["format_adherent"],
                    length_adherent=row["quality"]["length_adherent"],
                    truncated=row["stop"] == "length",
                    weak_matches=passed and bool(row["verdict"].get("both_empty")
                                                 or row["verdict"].get("both_all_null")),
                ))
        result[name] = groups
    return result


def nll_metrics(rows):
    """Aggregate NLL in nats over the same sampled tokens for all contexts.

    Also break out execution matches and failures. Higher NLL on a failed
    rollout can reflect disagreement with its SQL or with an unrelated token.
    Each output has its own shared tokens across the four conditions.
    """
    groups = defaultdict(lambda: {name: [0, 0.] for name in CONDITIONS})
    for row in rows:
        for region, values in row["nll"].items():
            for group in ("all", row["budget"], row["execution"]):
                for name, samples in values.items():
                    aggregate = groups[group, region][name]
                    aggregate[0] += len(samples)
                    aggregate[1] += fsum(samples)
    result = defaultdict(dict)
    for (group, region), values in groups.items():
        count, baseline = values["ordinary"]
        if not count or any(n != count for n, _ in values.values()):
            raise ValueError("NLL denominators must agree and be positive")
        result[group][region] = dict(
            tokens=count,
            mean_nll={name: loss / count for name, (_, loss) in values.items()},
            delta_nll={name: (loss - baseline) / count for name, (_, loss) in values.items()},
        )
    return result
