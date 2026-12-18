"""A single teacher instruction for all four requested reasoning budgets."""

COMMON_SYSTEM = (
    "Answer the question using only the schema. Return one read-only MySQL query. "
    "First, copy the requested budget into a literal <budget> tag, including for zero. "
    "The first line is exactly <budget>zero</budget>, <budget>low</budget>, "
    "<budget>medium</budget>, or <budget>high</budget>, according to the user message. "
    "Zero omits the thinking block only. For low, medium, and high, add a nonempty "
    "<think> block within the requested token limit. Then put the query inside "
    "<sql> and </sql>. Write no other text. Follow the examples' format."
)
SCHEMA_QUESTION = (
    "Schema:\nCREATE TABLE Orders (id INT, status VARCHAR(20));\n\n"
    "Question:\nHow many orders were paid?"
)
DEMO_QUERY = "<sql>SELECT COUNT(*) FROM Orders WHERE status = 'paid';</sql>"


def common_teacher_messages(user_message):
    """Return fixed demonstrations and the ordinary user message in chat order."""
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {"role": "user", "content": "Thinking budget: zero (no thinking block).\n\n" + SCHEMA_QUESTION},
        {"role": "assistant", "content": "<budget>zero</budget>\n" + DEMO_QUERY},
        {"role": "user", "content": "Thinking budget: low (at most 55 reasoning tokens).\n\n" + SCHEMA_QUESTION},
        {"role": "assistant", "content":
            "<budget>low</budget>\n<think>Filter Orders to paid rows and count them.</think>\n" + DEMO_QUERY},
        {"role": "user", "content": user_message},
    ]
