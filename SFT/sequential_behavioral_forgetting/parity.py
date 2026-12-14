"""Exact greedy checks against explicit native inference precision references."""


def matched_reference(actual, fp32, bf16=None):
    """Accept an exact native reference; never waive a mismatching token.

    vLLM loads BF16 weights while the original export check used FP32. A
    second native reference quantizes parameters explicitly to BF16, retaining
    FP32 positional buffers. Both references are saved for audit. If neither
    matches, stop instead of silently loosening a numerical tolerance.
    """
    if actual == fp32:
        return 'native_fp32'
    if bf16 is not None and actual == bf16:
        return 'native_bf16_parameters'
    raise ValueError(f'Native/vLLM greedy parity failed: actual={actual}, fp32={fp32}, bf16={bf16}')
