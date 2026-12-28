"""Budget-independent task identity and conservative exclusion decisions."""
import hashlib
import re
import unicodedata


def task_key(question, schema):
    """Hash normalized question/schema text, ignoring budget and source ID.

    This catches whitespace/case variants across exports. It does not claim to
    detect paraphrases or semantically equivalent schemas.
    """
    def normalized(text):
        return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))
    return hashlib.sha256((normalized(question) + "\0" + normalized(schema)).encode()).hexdigest()


def novel_tasks(rows, excluded_ids, excluded_keys):
    """Return one representative per novel question/schema, never per budget.

    rows are mappings with source_id, question and schema. Both source identity
    and content identity must be novel; exclusions apply before deduplication.
    """
    seen = set(excluded_keys)
    result = []
    for row in rows:
        key = task_key(row["question"], row["schema"])
        if str(row["source_id"]) not in excluded_ids and key not in seen:
            result.append(row)
            seen.add(key)
    return result
