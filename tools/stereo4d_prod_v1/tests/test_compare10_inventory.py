import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


TEST_ROOT = Path(__file__).resolve().parent
MODULE_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

import build_compare10_inventory as builder  # noqa: E402
from contract_utils import sha256_file  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


class Compare10InventoryTests(unittest.TestCase):
    def run_builder(self, output: Path, selection: Path | None = None) -> int:
        contract, _ = render_site_contract(output.parent / "site-contract")
        argv = [
            "build_compare10_inventory.py",
            "--output-dir",
            str(output),
            "--pipeline-contract",
            str(contract),
        ]
        if selection is not None:
            argv.extend(("--selection", str(selection)))
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            return builder.main()

    def test_frozen_selection_builds_exact_metadata_only_inventory(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-fixed10-inventory-") as raw:
            output = Path(raw) / "inventory"
            self.assertEqual(self.run_builder(output), 0)
            rows = [
                json.loads(line)
                for line in (output / "candidate_inventory.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            receipt = json.loads(
                (output / "inventory_receipt.json").read_text(encoding="utf-8")
            )
            selection = json.loads(
                (MODULE_ROOT / "config" / "rectifier_compare10_selection.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(len(rows), 10)
            self.assertEqual(
                [row["clip_id"] for row in rows],
                [row["clip_id"] for row in selection["clips"]],
            )
            self.assertEqual(len({row["video_id"] for row in rows}), 10)
            self.assertTrue(all(row["selection_order"] == index for index, row in enumerate(rows, 1)))
            self.assertEqual(
                sum(row["predicted_work_bytes"] for row in rows),
                receipt["reservation"]["profile_cap_bytes"],
            )
            self.assertFalse(receipt["reservation"]["is_empirical_measurement"])
            self.assertEqual(receipt["payload_operations"], [])
            self.assertEqual(receipt["publish_mode"], "disabled")
            self.assertEqual(receipt["cleanup_mode"], "disabled")
            self.assertEqual(
                receipt["candidate_inventory"]["sha256"],
                sha256_file(output / "candidate_inventory.jsonl"),
            )

    def test_duplicate_source_or_wrong_count_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-fixed10-invalid-") as raw:
            root = Path(raw)
            original = json.loads(
                (MODULE_ROOT / "config" / "rectifier_compare10_selection.json").read_text(
                    encoding="utf-8"
                )
            )
            original["clips"][1]["video_id"] = original["clips"][0]["video_id"]
            bad = root / "bad.json"
            bad.write_text(json.dumps(original), encoding="utf-8")
            output = root / "output"
            with self.assertRaisesRegex(RuntimeError, "distinct source"):
                self.run_builder(output, bad)
            self.assertFalse(output.exists())

            original["clips"] = original["clips"][:-1]
            bad_count = root / "bad-count.json"
            bad_count.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "exactly 10"):
                self.run_builder(output, bad_count)
            self.assertFalse(output.exists())

    def test_unexpected_selection_field_and_existing_output_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-fixed10-schema-") as raw:
            root = Path(raw)
            original = json.loads(
                (MODULE_ROOT / "config" / "rectifier_compare10_selection.json").read_text(
                    encoding="utf-8"
                )
            )
            original["clips"][0]["unreviewed"] = True
            bad = root / "bad.json"
            bad.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unexpected schema"):
                self.run_builder(root / "invalid", bad)

            output = root / "valid"
            self.assertEqual(self.run_builder(output), 0)
            with self.assertRaisesRegex(RuntimeError, "must be new"):
                self.run_builder(output)

    def test_reservation_conserves_non_divisible_cap(self):
        clips = [
            {"clip_id": f"clip-{index}", "video_id": f"video-{index}", "selection_class": "clean"}
            for index in range(3)
        ]
        rows = builder.build_inventory_rows(clips, "a" * 64, 10)
        self.assertEqual([row["predicted_work_bytes"] for row in rows], [4, 3, 3])
        self.assertEqual(sum(row["predicted_work_bytes"] for row in rows), 10)


if __name__ == "__main__":
    unittest.main()
