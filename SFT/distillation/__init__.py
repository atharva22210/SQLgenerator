"""Keep the experiment packages importable under their original Python names."""
from pathlib import Path

# Numeric chapter names are for readers. Search inside each chapter so
# Python and Modal can still import e.g. SFT.distillation.off_policy_kd.run.
# Keep the shared modules on the default package path.
for _chapter in (
    "01_cross_tokenizer_distillation",
    "02_qwen_distillation",
    "03_off_policy_self_distillation",
    "04_on_policy_self_distillation",
    "05_sequence_level_distillation",
):
    __path__.append(str(Path(__file__).parent / _chapter))
