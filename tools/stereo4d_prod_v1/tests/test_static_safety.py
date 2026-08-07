from __future__ import annotations

import ast
import unittest
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILES = sorted(MODULE_ROOT.glob("*.py"))


class StaticSafetyTests(unittest.TestCase):
    def test_runtime_python_parses(self):
        for path in RUNTIME_FILES:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_no_payload_deletion_or_cloud_transfer_calls(self):
        banned_attributes = {
            ("os", "remove"),
            ("os", "unlink"),
            ("shutil", "rmtree"),
            ("shutil", "move"),
        }
        banned_commands = {"rclone", "gsutil", "gcloud", "aws", "scp", "rsync", "rm"}
        for path in RUNTIME_FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr,
                        {"unlink", "rmdir"},
                        f"destructive path call in {path}:{node.lineno}",
                    )
                    if isinstance(node.func.value, ast.Name):
                        self.assertNotIn(
                            (node.func.value.id, node.func.attr),
                            banned_attributes,
                            f"destructive call in {path}:{node.lineno}",
                        )
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    first_token = node.value.strip().split(maxsplit=1)[0] if node.value.strip() else ""
                    self.assertNotIn(
                        first_token,
                        banned_commands,
                        f"transfer/delete command literal in {path}:{node.lineno}",
                    )

    def test_canonical_contract_is_physical_81(self):
        source = (MODULE_ROOT / "canonicalize_81f.py").read_text(encoding="utf-8")
        self.assertIn("FRAMES = 81", source)
        self.assertIn('"pts": "0..80 / 16"', source)
        self.assertNotIn('"-frames:v",\n        "84"', source)


if __name__ == "__main__":
    unittest.main()
