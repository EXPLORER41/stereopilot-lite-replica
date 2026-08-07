from __future__ import annotations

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

import build_compare10_inventory as inventory_builder  # noqa: E402
import build_phaseb_bundle as bundler  # noqa: E402
import build_release_plan as release_planner  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


class PhaseBBundleTests(unittest.TestCase):
    def make_metadata(self, root: Path, pipeline_contract: Path) -> Path:
        metadata = root / "metadata"
        inventory = metadata / "inventory"
        plan = metadata / "plan"
        with mock.patch.object(
            sys,
            "argv",
            [
                "build_compare10_inventory.py",
                "--output-dir",
                str(inventory),
                "--pipeline-contract",
                str(pipeline_contract),
            ],
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(inventory_builder.main(), 0)
        with mock.patch.object(
            sys,
            "argv",
            [
                "build_release_plan.py",
                "--inventory",
                str(inventory / "candidate_inventory.jsonl"),
                "--output-dir",
                str(plan),
                "--release-id",
                bundler.EXPECTED_RELEASE_ID,
                "--seed",
                bundler.EXPECTED_SELECTION_SEED,
                "--acceptance-profile",
                bundler.EXPECTED_PROFILE,
                "--pipeline-contract",
                str(pipeline_contract),
            ],
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(release_planner.main(), 0)
        return metadata

    def build(self, root: Path) -> tuple[Path, str]:
        pipeline_contract, contract_sha256 = render_site_contract(root)
        metadata = self.make_metadata(root, pipeline_contract)
        output = root / "bundle"
        summary = bundler.build_bundle(
            MODULE_ROOT,
            metadata,
            output,
            pipeline_contract,
            contract_sha256,
        )
        self.assertEqual(summary["status"], "verified")
        return output, contract_sha256

    def reseal_manifest(self, bundle: Path) -> None:
        manifest_path = bundle / bundler.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = []
        for role in bundler.PAYLOAD_PATHS:
            payload = bundle.joinpath(*role.split("/")).read_bytes()
            entries.append(bundler._entry(role, payload))
        manifest["files"] = entries
        manifest["file_count"] = len(entries)
        manifest["total_bytes"] = sum(item["size"] for item in entries)
        manifest["tree_sha256"] = bundler._tree_sha256(entries)
        # Deliberately leave semantic_bindings stale so the live semantic
        # verifier, rather than a forged binding, identifies the mutation.
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def test_build_and_verify_exact_non_self_referential_bundle(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-phaseb-bundle-") as raw:
            bundle, contract_sha256 = self.build(Path(raw))
            summary = bundler.verify_bundle(bundle, contract_sha256)
            manifest = json.loads(
                (bundle / bundler.MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertEqual(summary["file_count_excluding_manifest"], 31)
            self.assertEqual(summary["file_count_including_manifest"], 32)
            self.assertEqual(
                [item["path"] for item in manifest["files"]],
                list(bundler.PAYLOAD_PATHS),
            )
            self.assertNotIn(bundler.MANIFEST_NAME, bundler.PAYLOAD_PATHS)
            self.assertEqual(
                summary["semantic_bindings"]["official_sources_lock_sha256"],
                bundler.EXPECTED_LOCK_SHA256,
            )
            with self.assertRaisesRegex(RuntimeError, "external trust anchor"):
                bundler.verify_bundle(bundle, "0" * 64)

    def test_existing_output_is_rejected_without_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-phaseb-existing-") as raw:
            root = Path(raw)
            pipeline_contract, contract_sha256 = render_site_contract(root)
            metadata = self.make_metadata(root, pipeline_contract)
            output = root / "bundle"
            output.mkdir()
            marker = output / "owner.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "must be new"):
                bundler.build_bundle(
                    MODULE_ROOT,
                    metadata,
                    output,
                    pipeline_contract,
                    contract_sha256,
                )
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_missing_extra_and_tampered_payloads_are_rejected(self):
        for mutation in ("missing", "extra", "tampered"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(
                prefix=f"stereo4d-phaseb-{mutation}-"
            ) as raw:
                bundle, contract_sha256 = self.build(Path(raw))
                target = bundle / "caption_81f.py"
                if mutation == "missing":
                    target.rename(bundle / "caption_81f.py.saved")
                    with self.assertRaisesRegex(RuntimeError, "exact file set mismatch"):
                        bundler.verify_bundle(bundle, contract_sha256)
                elif mutation == "extra":
                    (bundle / "unexpected.txt").write_text("extra", encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, "exact file set mismatch"):
                        bundler.verify_bundle(bundle, contract_sha256)
                else:
                    with target.open("ab") as handle:
                        handle.write(b"\n# tampered\n")
                    with self.assertRaisesRegex(RuntimeError, "byte identity mismatch"):
                        bundler.verify_bundle(bundle, contract_sha256)

    def test_symlink_entry_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-phaseb-symlink-") as raw:
            bundle, contract_sha256 = self.build(Path(raw))
            link = bundle / "unexpected-link"
            link.write_text("simulated directory entry", encoding="utf-8")
            path_type = type(link)
            original = path_type.is_symlink

            def report_one_symlink(path: Path) -> bool:
                return path == link or original(path)

            # Windows CI may not grant SeCreateSymbolicLinkPrivilege.  Mocking
            # just this one directory entry deterministically exercises the
            # same fail-closed scanner branch on every platform.
            with mock.patch.object(path_type, "is_symlink", report_one_symlink):
                with self.assertRaisesRegex(RuntimeError, "may not contain symlinks"):
                    bundler.verify_bundle(bundle, contract_sha256)

    def test_resealed_old_lock_is_rejected_semantically(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-phaseb-old-lock-") as raw:
            bundle, contract_sha256 = self.build(Path(raw))
            lock_path = bundle / "config" / "official_sources.lock.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock["caption"]["snapshot_approval"]["status"] = "pending_owner_review"
            lock_path.write_text(
                json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            self.reseal_manifest(bundle)
            with self.assertRaisesRegex(RuntimeError, "promoted Phase-B official lock"):
                bundler.verify_bundle(bundle, contract_sha256)

    def test_resealed_metadata_lock_binding_error_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-phaseb-bad-binding-") as raw:
            bundle, contract_sha256 = self.build(Path(raw))
            receipt_path = bundle / "inventory" / "inventory_receipt.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt["official_sources_lock_sha256"] = "0" * 64
            receipt_path.write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            self.reseal_manifest(bundle)
            with self.assertRaisesRegex(RuntimeError, "inventory receipt identity/bindings"):
                bundler.verify_bundle(bundle, contract_sha256)

    def test_cli_verify_only_emits_compact_json(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-phaseb-cli-") as raw:
            bundle, contract_sha256 = self.build(Path(raw))
            trusted = bundler.verify_bundle(bundle, contract_sha256)
            stdout = io.StringIO()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "build_phaseb_bundle.py",
                    "--verify-only",
                    "--bundle-dir",
                    str(bundle),
                    "--expected-pipeline-contract-sha256",
                    contract_sha256,
                    "--expected-manifest-sha256",
                    trusted["manifest_sha256"],
                    "--expected-tree-sha256",
                    trusted["tree_sha256"],
                ],
            ), contextlib.redirect_stdout(stdout):
                self.assertEqual(bundler.main(), 0)
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["status"], "verified")
            self.assertEqual(summary["semantic_bindings"]["clip_count"], 10)
            with self.assertRaisesRegex(RuntimeError, "external trust anchor"):
                bundler.verify_bundle(
                    bundle,
                    contract_sha256,
                    expected_manifest_sha256="0" * 64,
                    expected_tree_sha256=trusted["tree_sha256"],
                )
            with self.assertRaisesRegex(RuntimeError, "external trust anchor"):
                bundler.verify_bundle(
                    bundle,
                    contract_sha256,
                    expected_manifest_sha256=trusted["manifest_sha256"],
                    expected_tree_sha256="0" * 64,
                )


if __name__ == "__main__":
    unittest.main()
