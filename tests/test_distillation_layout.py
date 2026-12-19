"""Check that chapter numbers never have to appear in Python or Modal imports."""
from importlib.util import find_spec
from pathlib import Path
import unittest


class DistillationLayoutTests(unittest.TestCase):
    def test_public_packages_resolve_inside_their_chapters(self):
        root = Path(__file__).resolve().parents[1] / "SFT" / "distillation"
        chapters = {
            "01_cross_tokenizer_distillation": ["off_policy_kd"],
            "02_qwen_distillation": ["qwen_off_policy_forward_kl", "qwen_on_policy"],
            "03_off_policy_self_distillation": ["self_distillation"],
            "04_on_policy_self_distillation": ["on_policy_self_distillation"],
        }
        for chapter, packages in chapters.items():
            for package in packages:
                with self.subTest(package=package):
                    spec = find_spec(f"SFT.distillation.{package}")
                    self.assertIsNotNone(spec)
                    self.assertEqual(Path(spec.origin).resolve(), root / chapter / package / "__init__.py")
