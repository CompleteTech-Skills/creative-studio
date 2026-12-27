"""Check that the Model3D entry point exposes its collider status."""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class Model3DDocumentationTest(unittest.TestCase):
    def test_models_entry_links_collider_status_within_size_limit(self):
        skill = (ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertLess(len(skill), 15000)
        entry = next(line for line in skill.splitlines() if line.startswith("- **Models:**"))
        target = "references/model3d/collider-vertex-limit-status.md"
        self.assertRegex(entry, r"\[[^\]]+\]\(" + re.escape(target) + r"\)")
        self.assertTrue((ROOT / target).is_file())


if __name__ == "__main__":
    unittest.main()
