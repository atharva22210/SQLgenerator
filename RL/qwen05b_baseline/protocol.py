"""Text-only prompt recovery and conservative code-fence normalization."""
import re


def recover_user(rendered):
    """Remove native50M role headers, preserving its complete user content.

    Qwen must receive text through its own chat template, never custom-BPE IDs
    or an already-rendered User/Assistant transcript treated as ordinary prose.
    Reference answers and populated fixture values are not added to the prompt.
    """
    first,last='User:\n','\n\nAssistant:\n'
    if not rendered.startswith(first) or not rendered.endswith(last):
        raise ValueError('Expected the original SFT single-user prompt boundaries')
    return rendered[len(first):-len(last)]


def normalize_wrapper(text):
    """Remove one whole-response SQL code fence, without rewriting SQL.

    Strict raw scoring is also retained. Extra prose, several blocks, and
    embedded SELECT snippets never receive a helpful reconstruction.
    """
    match=re.fullmatch(r'\s*```(?:sql|mysql)?[ \t]*\r?\n([\s\S]*?)\r?\n?```\s*',text,re.I)
    if match and '```' not in match[1]:return match[1].strip()
    return text
