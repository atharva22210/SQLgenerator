"""Separate model failures from cases where a reliable reward is unavailable."""
from RL.verifier.policy import extract_sql, UnsafeSQL


def classify(text, truncated, result):
    """Return reward and reason. A completed tagged query can lack only EOS.

    Bare SQL cut mid-generation is ambiguous, even when its prefix runs.
    Never infer a zero from a database or parser outage.
    """
    if result['reward'] is None:
        return None, result['failure_reason']
    if truncated:
        try:
            extract_sql(text)
        except UnsafeSQL:
            return 0, 'incomplete_at_cap'
        if not text.rstrip().endswith('</sql>'):
            return 0, 'incomplete_at_cap'
    return result['reward'], result['failure_reason']
