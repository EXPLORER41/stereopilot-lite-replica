from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path


TEST_ROOT = Path(__file__).resolve().parent
MODULE_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

from canonicalize_81f import assert_unique_manifest  # noqa: E402
from contract_utils import assert_run_workspace, load_pipeline_bundle  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


class ContractSafetyTests(unittest.TestCase):
    def test_shared_rectifier_utils_identity_is_required(self):
        lock = MODULE_ROOT / "config" / "official_sources.lock.json"
        public_example = MODULE_ROOT / "config" / "pipeline_contract.example.toml"
        with self.assertRaisesRegex(RuntimeError, "protected root must be absolute"):
            load_pipeline_bundle(public_example, lock)
        payload = json.loads(lock.read_text(encoding="utf-8"))
        del payload["pilot_baseline"]["utils_py_sha256"]
        with tempfile.TemporaryDirectory(prefix="stereo4d-lock-") as directory:
            root = Path(directory)
            contract, _ = render_site_contract(root / "site-contract")
            incomplete_lock = root / "official_sources.lock.json"
            incomplete_lock.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "utils_py_sha256"):
                load_pipeline_bundle(contract, incomplete_lock)

    def test_unsafe_clip_and_video_identifiers_are_rejected(self):
        unsafe_rows = (
            {"clip_id": "../escape", "video_id": "safe-source"},
            {"clip_id": "safe-clip", "video_id": "source/escape"},
            {"clip_id": "safe-clip", "video_id": ".."},
        )
        for row in unsafe_rows:
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                assert_unique_manifest([row], expected_clips=1)

    def test_workspace_inside_protected_root_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-protected-root-") as directory:
            protected = Path(directory) / "protected"
            protected.mkdir()
            with self.assertRaisesRegex(RuntimeError, "protected evidence/data root"):
                assert_run_workspace(protected / "new-run", [protected])


if __name__ == "__main__":
    unittest.main()
