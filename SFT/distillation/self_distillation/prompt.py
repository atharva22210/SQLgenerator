"""Plain-text retry prompts for a frozen SQL student."""

CAPS = {"zero": 0, "low": 55, "medium": 79, "high": 512}


def classify_attempt(quality, execution):
    """Choose exactly one outcome for analysis and retry routing."""
    if execution["status"] == "compared" and execution["equal"]:
        if quality["format_adherent"] and quality["length_adherent"]:
            return "accepted"
        return "format_or_length"
    if not quality["generated_sql"]:
        return "missing_sql"
    if execution["status"] == "compared":
        return "wrong_result"
    return "sql_error"


def retry_message(user_message, failed_answer, budget, outcome, reference_sql, error, quality):
    """Keep the ordinary prompt unchanged and append one focused repair hint."""
    if outcome == "format_or_length":
        failures = []
        if not quality["format_adherent"]:
            failures.append("make the response complete and fix the required tags")
        if not quality["length_adherent"]:
            failures.append("meet the original thinking limit")
        hint = "Your SQL returned the expected result. Keep the query and " + " and ".join(failures) + "."
    elif outcome == "wrong_result":
        hint = "Your query returned a different result on the training fixture. Use this reference query to repair it: " + reference_sql
    elif outcome == "sql_error":
        hint = "Your query could not be evaluated: " + (error or "SQL validation failed") + ". Check the schema and repair the query."
    elif outcome == "missing_sql":
        hint = "No complete SQL query was found. Return one complete query inside the SQL tags."
    else:
        raise ValueError(f"Cannot retry {outcome}")
    thinking = ("Do not include a thinking block." if budget == "zero" else
                f"Put reasoning inside <think> and </think> and use at most {CAPS[budget]} reasoning tokens.")
    return (
        f"{user_message}\n\nPrevious answer:\n{failed_answer}\n\nFeedback:\n{hint}\n\n"
        f"Write a complete replacement answer for the original question.\n"
        f"Begin with <budget>{budget}</budget>.\n{thinking}\n"
        "Put one read-only MySQL query inside <sql> and </sql>."
    )


def sql_repair_message(user_message, failed_sql, outcome, reference_sql, error):
    """Ask for a direct SQL answer, using the same evidence as the one-step retry."""
    _, rest = user_message.split("\n", 1)
    if outcome == "wrong_result":
        evidence = "The earlier query returned a different result. Reference SQL for repair: " + reference_sql
    elif outcome == "sql_error":
        evidence = "The earlier query could not be evaluated: " + (error or "SQL validation failed") + "."
    elif outcome == "format_or_length":
        evidence = "The earlier SQL returned the expected result. Keep it."
    elif outcome == "missing_sql":
        evidence = "The earlier answer had no complete SQL query."
    else:
        raise ValueError(f"Cannot repair {outcome}")
    return ("Thinking budget: zero (no thinking block).\n" + rest +
            "\n\nPrevious SQL:\n" + (failed_sql or "(none)") +
            "\n\nFeedback:\n" + evidence +
            "\nReturn one complete read-only MySQL query inside <sql> and </sql>.")


def explanation_message(user_message, budget, verified_sql):
    """Give the model a checked query and request only a short explanation."""
    return (
        f"{user_message}\n\nVerified SQL:\n<sql>{verified_sql}</sql>\n\n"
        "Explain how this exact query answers the question. Mention its key tables, "
        f"filters, joins, or aggregation as needed. Use at most {CAPS[budget]} thinking tokens. "
        "End the explanation with </think>. Do not rewrite the SQL."
    )


def assemble_explained_answer(budget, query, rationale):
    """Construct the normal response format while preserving verified SQL."""
    if budget == "zero":
        if rationale:
            raise ValueError("Zero-budget responses cannot include reasoning")
        return f"<budget>zero</budget>\n<sql>\n{query}\n</sql>"
    if not rationale.strip() or any(tag in rationale for tag in ("<think", "</think", "<sql", "</sql", "<budget")):
        raise ValueError("Expected one plain, nonempty explanation")
    return f"<budget>{budget}</budget>\n<think>\n{rationale.strip()}\n</think>\n<sql>\n{query}\n</sql>"
