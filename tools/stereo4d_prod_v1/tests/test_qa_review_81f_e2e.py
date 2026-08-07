from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import caption_81f  # noqa: E402
import check_qa_review_gate_81f as review_gate  # noqa: E402
import review_qa_81f as review  # noqa: E402
from contract_utils import load_pipeline_bundle, validate_release_plan  # noqa: E402
from tests.test_caption_81f_e2e import (  # noqa: E402
    CaptionFixture,
    PIPELINE_RELEASE,
    RELEASE_ID,
    SHARD_ID,
    sha256_file,
    write_json,
    write_jsonl,
)


class QAReviewE2ETests(unittest.TestCase):
    def prepare_inputs(self, root: Path, *, decision: str = "accept") -> tuple[CaptionFixture, Path]:
        fixture = CaptionFixture(root, selected_count=1, accepted_indices=(0,))
        media = (
            fixture.workspace
            / "artifacts"
            / "canonical_832x480_16fps_81f"
            / "pairs"
            / fixture.clip_id
            / "left.mp4"
        )
        right_media = media.with_name("right.mp4")
        right_media.write_bytes(b"synthetic physical-81 canonical right media\n")
        canonical_manifest = fixture.workspace / "manifests" / "canonical_manifest.jsonl"
        canonical_row = {
            "schema_version": 1,
            "pipeline_release": PIPELINE_RELEASE,
            "release_id": RELEASE_ID,
            "shard_id": SHARD_ID,
            "clip_id": fixture.clip_id,
            "video_id": fixture.video_id,
            "status": "canonicalized",
            "outputs": {
                "left": {
                    "pair_path": media.relative_to(fixture.workspace).as_posix(),
                    "size": media.stat().st_size,
                    "sha256": sha256_file(media),
                },
                "right": {
                    "pair_path": right_media.relative_to(fixture.workspace).as_posix(),
                    "size": right_media.stat().st_size,
                    "sha256": sha256_file(right_media),
                },
            },
        }
        write_jsonl(canonical_manifest, [canonical_row])
        qa_manifest = fixture.workspace / "qa" / "strict_stereo_qa.jsonl"
        qa_row = {
            "schema_version": 1,
            "pipeline_release": PIPELINE_RELEASE,
            "release_id": RELEASE_ID,
            "shard_id": SHARD_ID,
            "clip_id": fixture.clip_id,
            "video_id": fixture.video_id,
            "status": "hard_pass",
            "review_flags": ["high_vertical_residual_review"],
            "canonical_inputs": {
                "left": {"size": media.stat().st_size, "sha256": sha256_file(media)},
                "right": {
                    "size": right_media.stat().st_size,
                    "sha256": sha256_file(right_media),
                },
            },
        }
        write_jsonl(qa_manifest, [qa_row])
        qa_receipt = (
            fixture.workspace / "receipts" / "strict_qa_81f" / f"{fixture.clip_id}.json"
        )
        write_json(qa_receipt, qa_row)
        bundle = load_pipeline_bundle(fixture.contract, fixture.lock)
        plan_identity = validate_release_plan(
            fixture.release_plan,
            fixture.candidates,
            PIPELINE_RELEASE,
            RELEASE_ID,
            SHARD_ID,
            bundle["contract_sha256"],
            bundle["official_lock_sha256"],
            bundle["contract"],
        )
        qa_summary = fixture.workspace / "qa" / "strict_stereo_qa_summary.json"
        write_json(
            qa_summary,
            {
                "schema_version": 1,
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "selected_count": 1,
                "hard_pass_count": 1,
                "hard_fail_count": 0,
                "status": "complete",
                "candidate_manifest_sha256": sha256_file(fixture.candidates),
                "canonical_manifest_sha256": sha256_file(canonical_manifest),
                "qa_manifest_sha256": sha256_file(qa_manifest),
                "pipeline_contract_sha256": bundle["contract_sha256"],
                "official_sources_lock_sha256": bundle["official_lock_sha256"],
                "release_plan_sha256": plan_identity["release_plan_sha256"],
                "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
            },
        )
        decisions = root / "decisions.jsonl"
        write_jsonl(
            decisions,
            [
                {
                    "clip_id": fixture.clip_id,
                    "decision": decision,
                    "reviewer_id": "reviewer-1",
                    "rationale": "contact sheet was reviewed against the stereo QA flag",
                    "qa_receipt_sha256": sha256_file(qa_receipt),
                }
            ],
        )
        review_root = root / "review-output"
        args = argparse.Namespace(
            candidates=fixture.candidates,
            canonical_manifest=canonical_manifest,
            qa_manifest=qa_manifest,
            qa_summary=qa_summary,
            decisions=decisions,
            release_plan=fixture.release_plan,
            workspace=fixture.workspace,
            output_dir=review_root,
            release_id=RELEASE_ID,
            shard_id=SHARD_ID,
            expected_clips=1,
            pipeline_contract=fixture.contract,
            official_sources_lock=fixture.lock,
        )
        result = review.build(args)
        self.assertEqual(result["status"], "resolved")
        return fixture, review_root

    def test_explicit_acceptance_passes_independent_gate_and_caption_validator(self):
        with tempfile.TemporaryDirectory(prefix="qa-review-e2e-") as directory:
            fixture, review_root = self.prepare_inputs(Path(directory))
            gate = review_gate.check(
                argparse.Namespace(
                    candidates=fixture.candidates,
                    release_plan=fixture.release_plan,
                    canonical_manifest=fixture.workspace / "manifests" / "canonical_manifest.jsonl",
                    qa_manifest=fixture.workspace / "qa" / "strict_stereo_qa.jsonl",
                    qa_summary=fixture.workspace / "qa" / "strict_stereo_qa_summary.json",
                    decisions=review_root.parent / "decisions.jsonl",
                    workspace=fixture.workspace,
                    review_root=review_root,
                    release_id=RELEASE_ID,
                    shard_id=SHARD_ID,
                    expected_clips=1,
                    pipeline_contract=fixture.contract,
                    official_sources_lock=fixture.lock,
                )
            )
            self.assertEqual(gate["status"], "pass")
            bundle = load_pipeline_bundle(fixture.contract, fixture.lock)
            plan_identity = validate_release_plan(
                fixture.release_plan,
                fixture.candidates,
                PIPELINE_RELEASE,
                RELEASE_ID,
                SHARD_ID,
                bundle["contract_sha256"],
                bundle["official_lock_sha256"],
                bundle["contract"],
            )
            upstream = caption_81f.validate_upstream(
                candidates_path=fixture.candidates,
                upstream_manifest_path=review_root / "reviewed_accepted_manifest.jsonl",
                upstream_gate_path=review_root / "reviewed_acceptance_gate.json",
                release_plan_path=fixture.release_plan,
                workspace=fixture.workspace,
                release_id=RELEASE_ID,
                shard_id=SHARD_ID,
                expected_clips=1,
                bundle=bundle,
                plan_identity=plan_identity,
            )
            self.assertEqual(upstream["expected_clips"], 1)

    def test_explicit_rejection_is_resolved_and_gate_passes_subset_contract(self):
        with tempfile.TemporaryDirectory(prefix="qa-review-reject-") as directory:
            fixture, review_root = self.prepare_inputs(Path(directory), decision="reject")
            gate = review_gate.check(
                argparse.Namespace(
                    candidates=fixture.candidates,
                    release_plan=fixture.release_plan,
                    canonical_manifest=fixture.workspace / "manifests" / "canonical_manifest.jsonl",
                    qa_manifest=fixture.workspace / "qa" / "strict_stereo_qa.jsonl",
                    qa_summary=fixture.workspace / "qa" / "strict_stereo_qa_summary.json",
                    decisions=review_root.parent / "decisions.jsonl",
                    workspace=fixture.workspace,
                    review_root=review_root,
                    release_id=RELEASE_ID,
                    shard_id=SHARD_ID,
                    expected_clips=1,
                    pipeline_contract=fixture.contract,
                    official_sources_lock=fixture.lock,
                )
            )
            self.assertEqual(gate["status"], "pass")
            self.assertEqual(gate["rejected_count"], 1)
            self.assertEqual(gate["unresolved_count"], 0)
            self.assertEqual(gate["accepted_count"], 0)

    def test_independent_gate_rejects_a_changed_decision_source(self):
        with tempfile.TemporaryDirectory(prefix="qa-review-tamper-") as directory:
            fixture, review_root = self.prepare_inputs(Path(directory))
            decisions = review_root.parent / "decisions.jsonl"
            qa_receipt = (
                fixture.workspace
                / "receipts"
                / "strict_qa_81f"
                / f"{fixture.clip_id}.json"
            )
            write_jsonl(
                decisions,
                [
                    {
                        "clip_id": fixture.clip_id,
                        "decision": "accept",
                        "reviewer_id": "reviewer-1",
                        "rationale": "changed after the review artifacts were sealed",
                        "qa_receipt_sha256": sha256_file(qa_receipt),
                    }
                ],
            )
            with self.assertRaisesRegex(RuntimeError, "decision|summary"):
                review_gate.check(
                    argparse.Namespace(
                        candidates=fixture.candidates,
                        release_plan=fixture.release_plan,
                        canonical_manifest=fixture.workspace
                        / "manifests"
                        / "canonical_manifest.jsonl",
                        qa_manifest=fixture.workspace / "qa" / "strict_stereo_qa.jsonl",
                        qa_summary=fixture.workspace
                        / "qa"
                        / "strict_stereo_qa_summary.json",
                        decisions=decisions,
                        workspace=fixture.workspace,
                        review_root=review_root,
                        release_id=RELEASE_ID,
                        shard_id=SHARD_ID,
                        expected_clips=1,
                        pipeline_contract=fixture.contract,
                        official_sources_lock=fixture.lock,
                    )
                )


if __name__ == "__main__":
    unittest.main()
