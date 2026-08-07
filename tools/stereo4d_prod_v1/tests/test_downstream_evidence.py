from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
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

import build_release_plan  # noqa: E402
import downstream_evidence as evidence  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    evidence.atomic_publish_json(path, payload)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


class DownstreamEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.payloads: dict[Path, Path] = {}
        self.stage_files: dict[tuple[Path, str, str], Path] = {}
        config = self.root / "config"
        self.contract, _ = render_site_contract(config)
        self.lock = config / "official_sources.lock.json"
        self.lock.write_bytes(
            (MODULE_ROOT / "config" / "official_sources.lock.json").read_bytes()
        )
        selection = json.loads(
            (MODULE_ROOT / "config" / "rectifier_compare10_selection.json").read_text(
                encoding="utf-8"
            )
        )
        self.selection = selection["clips"]
        cap = 8 * 1024**3
        share, remainder = divmod(cap, len(self.selection))
        inventory_rows = []
        for index, selected in enumerate(self.selection, start=1):
            inventory_rows.append(
                {
                    "clip_id": selected["clip_id"],
                    "video_id": selected["video_id"],
                    "predicted_work_bytes": share + (1 if index <= remainder else 0),
                    "predicted_work_bytes_basis": (
                        "equal_share_of_frozen_profile_byte_cap_not_empirical_size_estimate"
                    ),
                    "selection_order": index,
                    "selection_class": selected["selection_class"],
                    "fixed_selection_sha256": evidence.RECTIFIER_COMPARE10_SELECTION_SHA256,
                }
            )
        inventory = self.root / "inventory.jsonl"
        write_jsonl(inventory, inventory_rows)
        self.release_root = self.root / "release"
        argv = [
            "build_release_plan.py",
            "--inventory",
            str(inventory),
            "--output-dir",
            str(self.release_root),
            "--pipeline-contract",
            str(self.contract),
            "--official-sources-lock",
            str(self.lock),
            "--release-id",
            "release-test",
            "--acceptance-profile",
            "rectifier_compare10",
            "--seed",
            "fixed-test-seed",
        ]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(build_release_plan.main(), 0)
        self.release_plan = self.release_root / "release_plan.json"
        plan = json.loads(self.release_plan.read_text(encoding="utf-8"))
        self.shard_id = plan["shards"][0]["shard_id"]
        self.candidates = self.release_root / plan["shards"][0]["manifest"]
        self.candidate_rows, _ = evidence.read_jsonl_snapshot(self.candidates)
        self.assertEqual(
            [(row["clip_id"], row["video_id"]) for row in self.candidate_rows],
            [(row["clip_id"], row["video_id"]) for row in self.selection],
        )
        self.bundle = evidence.load_pipeline_bundle(self.contract, self.lock)
        upstream_root = self.root / "upstream"
        upstream_root.mkdir()
        self.upstream = upstream_root / "final_envelope.json"
        write_json(
            self.upstream,
            {
                "schema_version": 1,
                "status": "pass",
                "authority": "sole_promotion_authority",
                "promotion_authorized": False,
                "run_id": "rectifier-run-test",
            },
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def initialize(self, name: str) -> Path:
        root = self.root / name
        payload_workspace = self.root / f"{name}-shared-payload"
        result = evidence.init_evidence(
            argparse.Namespace(
                candidates=self.candidates,
                release_plan=self.release_plan,
                upstream_envelope=self.upstream,
                evidence_root=root,
                pipeline_contract=self.contract,
                official_sources_lock=self.lock,
                payload_workspace=payload_workspace,
            )
        )
        self.assertEqual(result["status"], "initialized")
        self.assertEqual(
            result["workspace_identity"]["rectifier_compare10_selection_sha256"],
            evidence.RECTIFIER_COMPARE10_SELECTION_SHA256,
        )
        self.payloads[root] = payload_workspace.resolve()
        return root

    def prepare(self, root: Path, stage: str) -> Path:
        if stage == "cache":
            payload = self.root / f"{root.name}-cache-generation"
            mode = "external_generation"
            generation_id = "cache-generation-0001"
        else:
            payload = self.payloads[root]
            mode = "shared_shard"
            generation_id = None
        evidence.prepare_stage(
            argparse.Namespace(
                evidence_root=root,
                stage=stage,
                payload_workspace=payload,
                payload_workspace_mode=mode,
                generation_id=generation_id,
            )
        )
        return payload

    def record(
        self,
        root: Path,
        stage: str,
        payload: Path,
        gate: Path,
        artifacts: list[tuple[str, Path]],
    ) -> dict[str, object]:
        for role, path in artifacts:
            self.stage_files[(root, stage, role)] = path
        self.stage_files[(root, stage, evidence.STAGE_GATE_ROLES[stage])] = gate
        return evidence.record_stage(
            argparse.Namespace(
                evidence_root=root,
                stage=stage,
                payload_workspace=payload,
                gate_evidence=gate,
                artifact=[f"{role}={path}" for role, path in artifacts],
            )
        )

    def common(self) -> dict[str, object]:
        return {
            "pipeline_release": self.bundle["pipeline_release"],
            "release_id": "release-test",
            "shard_id": self.shard_id,
        }

    def hashes(self) -> dict[str, str]:
        plan = json.loads(self.release_plan.read_text(encoding="utf-8"))
        return {
            "candidate": evidence.sha256_file(self.candidates),
            "contract": evidence.sha256_file(self.contract),
            "lock": evidence.sha256_file(self.lock),
            "plan": evidence.sha256_file(self.release_plan),
            "shard": plan["shards"][0]["manifest_sha256"],
        }

    def make_rectification(
        self, root: Path, *, gate_mutation: dict[str, object] | None = None
    ) -> tuple[Path, list[tuple[str, Path]]]:
        payload = self.prepare(root, "rectification")
        stage_root = payload / "synthetic-stage-evidence" / "rectification"
        stage_root.mkdir(parents=True, exist_ok=True)
        implementation = self.bundle["approved_rectifiers"][0]
        hashes = self.hashes()
        pts_sha = "7" * 64
        rows = []
        for index, candidate in enumerate(self.candidate_rows):
            rows.append(
                {
                    "schema_version": 1,
                    **self.common(),
                    "clip_id": candidate["clip_id"],
                    "video_id": candidate["video_id"],
                    "status": "verified_existing",
                    "implementation_id": implementation["implementation_id"],
                    "official_code_revision": implementation["code_revision"],
                    "rectifier_sha256": implementation["script_sha256"],
                    "current_promoted_lock_sha256": hashes["lock"],
                    "current_pipeline_contract_sha256": hashes["contract"],
                    "npz": {
                        "raw_video_id": candidate["video_id"],
                        "timestamp_count": 199,
                        "first_timestamp_us": 0,
                        "last_timestamp_us": 6600000,
                        "timestamp_span_us": 6600000,
                        "sha256": f"{index + 1:064x}",
                        "size": 1024 + index,
                    },
                    "left": {
                        "sha256": f"{index + 101:064x}",
                        "size": 2000 + index,
                        "decoded_frames": 199,
                        "pts_sha256": pts_sha,
                        "first_pts": "0.000000",
                        "last_pts": "6.600000",
                    },
                    "right": {
                        "sha256": f"{index + 201:064x}",
                        "size": 3000 + index,
                        "decoded_frames": 199,
                        "pts_sha256": pts_sha,
                        "first_pts": "0.000000",
                        "last_pts": "6.600000",
                    },
                }
            )
        manifest = stage_root / "rectification_manifest.jsonl"
        write_jsonl(manifest, rows)
        manifest_identity = evidence.file_identity(manifest, "rectification_manifest")
        semantic = evidence.semantic_rectification_manifest_sha256(rows)
        summary = stage_root / "rectification_adapter_summary.json"
        write_json(
            summary,
            {
                "schema_version": 1,
                "stage": "rectification",
                "status": "pass",
                **self.common(),
                "selected_arm": "candidate",
                "implementation": implementation,
                "rectified_count": 10,
                "candidate_manifest_sha256": hashes["candidate"],
                "pipeline_contract_sha256": hashes["contract"],
                "official_sources_lock_sha256": hashes["lock"],
                "release_plan_sha256": hashes["plan"],
                "acceptance_profile": "rectifier_compare10",
                "semantic_rectification_manifest_sha256": semantic,
                "manifest": manifest_identity,
            },
        )
        summary_identity = evidence.file_identity(summary, "rectification_adapter_summary")
        gate = stage_root / "stage_envelope.json"
        gate_payload: dict[str, object] = {
            "schema_version": 1,
            "stage": "rectification",
            "status": "pass",
            **self.common(),
            "clip_count": 10,
            "rectified_count": 10,
            "candidate_manifest_sha256": hashes["candidate"],
            "pipeline_contract_sha256": hashes["contract"],
            "official_sources_lock_sha256": hashes["lock"],
            "release_plan_sha256": hashes["plan"],
            "acceptance_profile": "rectifier_compare10",
            "selected_arm": "candidate",
            "implementation": implementation,
            "artifacts": [manifest_identity, summary_identity],
            "safety": evidence.ENVELOPE_SAFETY,
        }
        if gate_mutation:
            gate_payload.update(gate_mutation)
        write_json(gate, gate_payload)
        return gate, [
            ("rectification_manifest", manifest),
            ("rectification_adapter_summary", summary),
        ]

    def make_canonical(self, root: Path) -> tuple[Path, list[tuple[str, Path]]]:
        payload = self.prepare(root, "canonical_81f")
        stage_root = payload / "synthetic-stage-evidence" / "canonical_81f"
        hashes = self.hashes()
        rectification_summary = json.loads(
            self.stage_files[(root, "rectification", "rectification_adapter_summary")].read_text(
                encoding="utf-8"
            )
        )
        rectification_sha = rectification_summary[
            "semantic_rectification_manifest_sha256"
        ]
        config_sha = "a" * 64
        artifacts: list[tuple[str, Path]] = []
        candidate_gate: Path | None = None
        for arm in ("reference", "candidate"):
            arm_root = stage_root / arm
            arm_root.mkdir(parents=True, exist_ok=True)
            contract_hash = hashlib.sha256(
                "\0".join((config_sha, hashes["candidate"], rectification_sha)).encode(
                    "ascii"
                )
            ).hexdigest()
            rows = [
                {
                    "schema_version": 1,
                    **self.common(),
                    "clip_id": candidate["clip_id"],
                    "video_id": candidate["video_id"],
                    "status": "canonicalized",
                    "candidate_manifest_sha256": hashes["candidate"],
                    "rectification_manifest_sha256": rectification_sha,
                    "config_sha256": config_sha,
                    "contract_hash": contract_hash,
                    "outputs": {
                        "left": {"sha256": f"{index + 301:064x}", "size": 4000 + index},
                        "right": {"sha256": f"{index + 401:064x}", "size": 5000 + index},
                    },
                }
                for index, candidate in enumerate(self.candidate_rows)
            ]
            manifest = arm_root / "canonical_manifest.jsonl"
            write_jsonl(manifest, rows)
            summary = arm_root / "canonical_summary.json"
            write_json(
                summary,
                {
                    "schema_version": 1,
                    **self.common(),
                    "selected_count": 10,
                    "successful_count": 10,
                    "failed_count": 0,
                    "physical_contract": evidence.PHYSICAL_CONTRACT,
                    "candidate_manifest_sha256": hashes["candidate"],
                    "rectification_manifest_sha256": rectification_sha,
                    "config_sha256": config_sha,
                    "contract_hash": contract_hash,
                    "pipeline_contract_sha256": hashes["contract"],
                    "official_sources_lock_sha256": hashes["lock"],
                    "release_plan_sha256": hashes["plan"],
                    "shard_manifest_sha256": hashes["shard"],
                    "status": "complete",
                    "canonical_manifest_sha256": evidence.sha256_file(manifest),
                },
            )
            gate = arm_root / "canonical_gate.json"
            write_json(
                gate,
                {
                    "status": "pass",
                    "clip_count": 10,
                    "physical_contract": evidence.PHYSICAL_CONTRACT,
                    "candidate_manifest_sha256": hashes["candidate"],
                    "rectification_manifest_sha256": rectification_sha,
                    "canonical_manifest_sha256": evidence.sha256_file(manifest),
                },
            )
            artifacts.extend(
                [
                    (f"{arm}_canonical_manifest", manifest),
                    (f"{arm}_canonical_summary", summary),
                ]
            )
            if arm == "reference":
                artifacts.append(("reference_canonical_gate_evidence", gate))
            else:
                candidate_gate = gate
        assert candidate_gate is not None
        return candidate_gate, artifacts

    def make_comparison(
        self, root: Path, *, status: str = "pass"
    ) -> tuple[Path, list[tuple[str, Path]]]:
        payload = self.prepare(root, "canonical_compare")
        stage_root = payload / "synthetic-stage-evidence" / "canonical_compare"
        stage_root.mkdir(parents=True, exist_ok=True)
        plan = json.loads((root / "orchestration_plan.json").read_text(encoding="utf-8"))
        canonical_ids = evidence.receipt_artifact_identities(root, "canonical_81f")
        report = stage_root / "canonical_comparison.json"
        results = []
        for candidate in self.candidate_rows:
            eye = {"decoded_exact": True, "exact_frame_count": 81}
            results.append(
                {
                    "clip_id": candidate["clip_id"],
                    "video_id": candidate["video_id"],
                    "decoded_exact": True,
                    "eyes": {"left": dict(eye), "right": dict(eye)},
                }
            )
        arm_evidence = {}
        for arm in ("reference", "candidate"):
            summary = json.loads(
                self.stage_files[(root, "canonical_81f", f"{arm}_canonical_summary")].read_text(
                    encoding="utf-8"
                )
            )
            arm_evidence[arm] = {
                "workspace_identity": evidence.standard_payload_workspace_identity(plan),
                "workspace_identity_evidence": {"size": 1, "sha256": "9" * 64},
                "canonical_manifest": canonical_ids[f"{arm}_canonical_manifest"],
                "canonical_summary": canonical_ids[f"{arm}_canonical_summary"],
                "canonical_gate_evidence": canonical_ids[
                    f"{arm}_canonical_gate_evidence"
                ],
                "rectification_manifest_sha256": summary[
                    "rectification_manifest_sha256"
                ],
                "config_sha256": summary["config_sha256"],
            }
        write_json(
            report,
            {
                "schema_version": 1,
                "pipeline_release": self.bundle["pipeline_release"],
                "status": status,
                "authority": "canonical81_decoded_exact_comparison",
                "comparison_scope": "same frozen shard; two disjoint canonical 81-frame workspaces",
                "comparison_method": "decoded RGB24 np.array_equal",
                "profile": plan["profile"],
                "profile_evidence": plan["inputs"]["profile"],
                "candidate_manifest": plan["inputs"]["candidate_manifest"],
                "release_plan": plan["inputs"]["release_plan"],
                "release_plan_binding": plan["release_plan_binding"],
                "pipeline_contract": plan["inputs"]["pipeline_contract"],
                "official_sources_lock": plan["inputs"]["official_sources_lock"],
                "physical_contract": evidence.PHYSICAL_CONTRACT,
                "expected_clips": 10,
                "decoded_exact_clip_count": 10 if status == "pass" else 9,
                "reference_evidence": arm_evidence["reference"],
                "candidate_evidence": arm_evidence["candidate"],
                "tools": {
                    "comparator": {"size": 1, "sha256": "1" * 64},
                    "canonicalizer": {"size": 1, "sha256": "2" * 64},
                    "canonical_gate": {"size": 1, "sha256": "3" * 64},
                    "ffmpeg": {"size": 1, "sha256": "4" * 64},
                    "ffprobe": {"size": 1, "sha256": "5" * 64},
                    "numpy_version": "synthetic",
                },
                "results": results,
                "safety": {
                    "contains_absolute_machine_paths": False,
                    "overwrite_allowed": False,
                    "delete_attempted": False,
                    "move_attempted": False,
                    "cloud_transfer_attempted": False,
                },
            },
        )
        return report, [("canonical_comparison_report", report)]

    def make_qa(
        self, root: Path, *, accepted_count: int
    ) -> tuple[Path, list[tuple[str, Path]]]:
        payload = self.prepare(root, "qa_reviewed")
        stage_root = payload / "synthetic-stage-evidence" / "qa_reviewed"
        stage_root.mkdir(parents=True, exist_ok=True)
        hashes = self.hashes()
        canonical = evidence.receipt_artifact_identities(root, "canonical_81f")
        canonical_sha = canonical["candidate_canonical_manifest"]["sha256"]
        qa_manifest = stage_root / "qa_manifest.jsonl"
        write_jsonl(
            qa_manifest,
            [
                {"clip_id": row["clip_id"], "video_id": row["video_id"], "status": "hard_pass"}
                for row in self.candidate_rows
            ],
        )
        qa_summary = stage_root / "qa_summary.json"
        write_json(
            qa_summary,
            {
                "schema_version": 1,
                **self.common(),
                "selected_count": 10,
                "hard_pass_count": 10,
                "hard_fail_count": 0,
                "status": "complete",
                "candidate_manifest_sha256": hashes["candidate"],
                "canonical_manifest_sha256": canonical_sha,
                "qa_manifest_sha256": evidence.sha256_file(qa_manifest),
                "pipeline_contract_sha256": hashes["contract"],
                "official_sources_lock_sha256": hashes["lock"],
                "release_plan_sha256": hashes["plan"],
                "shard_manifest_sha256": hashes["shard"],
            },
        )
        decisions = stage_root / "review_decisions.jsonl"
        write_jsonl(decisions, [])
        resolutions = stage_root / "review_resolution_manifest.jsonl"
        resolution_rows = [
            {
                "clip_id": row["clip_id"],
                "video_id": row["video_id"],
                "status": "accepted" if index < accepted_count else "rejected",
            }
            for index, row in enumerate(self.candidate_rows)
        ]
        write_jsonl(resolutions, resolution_rows)
        accepted = stage_root / "reviewed_accepted_manifest.jsonl"
        accepted_rows = [
            {
                "schema_version": 1,
                **self.common(),
                "clip_id": row["clip_id"],
                "video_id": row["video_id"],
                "status": "accepted",
                "physical_contract": evidence.PHYSICAL_CONTRACT,
                "candidate_manifest_sha256": hashes["candidate"],
                "canonical_manifest_sha256": canonical_sha,
                "qa_manifest_sha256": evidence.sha256_file(qa_manifest),
            }
            for row in self.candidate_rows[:accepted_count]
        ]
        write_jsonl(accepted, accepted_rows)
        review_summary = stage_root / "review_summary.json"
        summary_payload = {
            "schema_version": 1,
            "stage": "qa_reviewed",
            "status": "resolved",
            **self.common(),
            "selected_count": 10,
            "reviewed_count": 10,
            "accepted_count": accepted_count,
            "rejected_count": 10 - accepted_count,
            "unresolved_count": 0,
            "physical_contract": evidence.PHYSICAL_CONTRACT,
            "candidate_manifest_sha256": hashes["candidate"],
            "canonical_manifest_sha256": canonical_sha,
            "qa_manifest_sha256": evidence.sha256_file(qa_manifest),
            "qa_summary_sha256": evidence.sha256_file(qa_summary),
            "decisions_manifest_sha256": evidence.sha256_file(decisions),
            "resolution_manifest_sha256": evidence.sha256_file(resolutions),
            "accepted_manifest_sha256": evidence.sha256_file(accepted),
            "pipeline_contract_sha256": hashes["contract"],
            "official_sources_lock_sha256": hashes["lock"],
            "release_plan_sha256": hashes["plan"],
            "shard_manifest_sha256": hashes["shard"],
            "acceptance_profile": "rectifier_compare10",
        }
        write_json(review_summary, summary_payload)
        gate = stage_root / "reviewed_acceptance_gate.json"
        write_json(
            gate,
            {
                **summary_payload,
                "status": "pass",
                "review_summary_sha256": evidence.sha256_file(review_summary),
                "safety": evidence.ENVELOPE_SAFETY,
            },
        )
        return gate, [
            ("qa_manifest", qa_manifest),
            ("qa_summary", qa_summary),
            ("review_decisions_manifest", decisions),
            ("review_resolution_manifest", resolutions),
            ("reviewed_accepted_manifest", accepted),
            ("review_summary", review_summary),
        ]

    def make_caption(self, root: Path) -> tuple[Path, list[tuple[str, Path]]]:
        payload = self.prepare(root, "caption")
        stage_root = payload / "synthetic-stage-evidence" / "caption"
        stage_root.mkdir(parents=True, exist_ok=True)
        hashes = self.hashes()
        qa = evidence.receipt_artifact_identities(root, "qa_reviewed")
        accepted_rows = evidence.prior_artifact_jsonl(
            root, "qa_reviewed", "reviewed_accepted_manifest"
        )
        accepted_ids = [row["clip_id"] for row in accepted_rows]
        count = len(accepted_ids)
        manifest = stage_root / "caption_manifest.jsonl"
        write_jsonl(
            manifest,
            [{"stem": clip_id, "domain_label": "parallel"} for clip_id in accepted_ids],
        )
        audit = stage_root / "caption_audit_manifest.jsonl"
        write_jsonl(audit, [{"clip_id": clip_id, "caption": "synthetic"} for clip_id in accepted_ids])
        physical = {"input_eye": "left", **evidence.PHYSICAL_CONTRACT}
        sampled = [0, 10, 20, 30, 40, 50, 60, 70, 80]
        decode = {"mode": "synthetic-frozen"}
        dataset_view = {"accepted_stem_count": count, "payload_tree_sha256": "6" * 64}
        config_sha = "b" * 64
        contract_hash = "c" * 64
        canonical = evidence.receipt_artifact_identities(root, "canonical_81f")
        summary = stage_root / "caption_summary.json"
        summary_payload = {
            "schema_version": 1,
            **self.common(),
            "selected_count": 10,
            "accepted_input_count": count,
            "rejected_upstream_count": 10 - count,
            "caption_count": count,
            "empty_caption_count": 0,
            "failed_count": 0,
            "status": "complete",
            "physical_contract": physical,
            "sampled_frame_indices": sampled,
            "decode_contract": decode,
            "batch_process_count": 1,
            "dataset_view": dataset_view,
            "config_sha256": config_sha,
            "contract_hash": contract_hash,
            "candidate_manifest_sha256": hashes["candidate"],
            "upstream_manifest_sha256": qa["reviewed_accepted_manifest"]["sha256"],
            "upstream_gate_sha256": qa["qa_review_gate_evidence"]["sha256"],
            "canonical_manifest_sha256": canonical["candidate_canonical_manifest"]["sha256"],
            "qa_manifest_sha256": qa["qa_manifest"]["sha256"],
            "release_plan_sha256": hashes["plan"],
            "shard_manifest_sha256": hashes["shard"],
            "pipeline_contract_sha256": hashes["contract"],
            "official_sources_lock_sha256": hashes["lock"],
            "caption_manifest_sha256": evidence.sha256_file(manifest),
            "caption_audit_manifest_sha256": evidence.sha256_file(audit),
        }
        write_json(summary, summary_payload)
        gate = stage_root / "caption_gate.json"
        gate_payload = {
            "schema_version": 1,
            "status": "pass",
            **self.common(),
            "selected_count": 10,
            "accepted_count": count,
            "rejected_count": 10 - count,
            "unresolved_count": 0,
            "caption_count": count,
            "empty_caption_count": 0,
            "accepted_input_count": count,
            "rejected_upstream_count": 10 - count,
            "batch_process_count": 1,
            "caption_manifest_sha256": evidence.sha256_file(manifest),
            "caption_audit_manifest_sha256": evidence.sha256_file(audit),
            "candidate_manifest_sha256": hashes["candidate"],
            "upstream_manifest_sha256": qa["reviewed_accepted_manifest"]["sha256"],
            "upstream_gate_sha256": qa["qa_review_gate_evidence"]["sha256"],
            "shard_manifest_sha256": hashes["shard"],
            "release_plan_sha256": hashes["plan"],
            "pipeline_contract_sha256": hashes["contract"],
            "official_sources_lock_sha256": hashes["lock"],
            "physical_contract": physical,
            "sampled_frame_indices": sampled,
            "decode_contract": decode,
            "dataset_view": dataset_view,
            "config_sha256": config_sha,
            "contract_hash": contract_hash,
        }
        write_json(gate, gate_payload)
        return gate, [
            ("caption_manifest", manifest),
            ("caption_audit_manifest", audit),
            ("caption_summary", summary),
        ]

    def make_cache(self, root: Path) -> tuple[Path, list[tuple[str, Path]]]:
        payload = self.prepare(root, "cache")
        stage_root = payload / "synthetic-stage-evidence" / "cache"
        stage_root.mkdir(parents=True, exist_ok=True)
        plan = json.loads((root / "orchestration_plan.json").read_text(encoding="utf-8"))
        caption = evidence.receipt_artifact_identities(root, "caption")
        accepted = len(
            evidence.prior_artifact_jsonl(root, "qa_reviewed", "reviewed_accepted_manifest")
        )
        caption_gate = evidence.prior_artifact_json(root, "caption", "caption_gate_evidence")
        contract = {
            "schema_version": 1,
            "stage": "cache_dual_81f",
            **self.common(),
            "expected_count": accepted,
            "selected_count": 10,
            "accepted_count": accepted,
            "rejected_count": 10 - accepted,
            "unresolved_count": 0,
            "bucket": [832, 480, 81],
            "model_identity": "wan_stereo_dual",
            "cache_namespace": "wan_stereo",
            "plan_identity": plan["release_plan_binding"],
            "inputs": {
                "caption_manifest": caption["caption_manifest"],
                "caption_gate": caption["caption_gate_evidence"],
            },
            "caption_dataset_view": caption_gate["dataset_view"],
        }
        contract_hash = evidence.canonical_json_sha256(contract)
        cache_files = [
            {"role": f"cache/{index:04d}.safetensors", "size": 10, "sha256": f"{index + 501:064x}"}
            for index in range(accepted)
        ]
        receipt = stage_root / "cache_receipt.json"
        write_json(
            receipt,
            {
                "schema_version": 1,
                "status": "complete",
                "stage": "cache_dual_81f",
                **self.common(),
                "contract_hash": contract_hash,
                "contract": contract,
                "cache": {
                    "file_count": len(cache_files),
                    "files": cache_files,
                    "audit": {"status": "pass", "expected_count": accepted},
                },
            },
        )
        gate = stage_root / "cache_gate.json"
        write_json(
            gate,
            {
                "schema_version": 1,
                "status": "pass",
                "stage": "cache_dual_81f",
                **self.common(),
                "contract_hash": contract_hash,
                "expected_count": accepted,
                "selected_count": 10,
                "accepted_count": accepted,
                "rejected_count": 10 - accepted,
                "unresolved_count": 0,
                "cache_file_count": len(cache_files),
                "cache_namespace": "wan_stereo",
                "model_identity": "wan_stereo_dual",
                "bucket": [832, 480, 81],
                "caption_dataset_view": caption_gate["dataset_view"],
                "receipt": evidence.file_identity(receipt, "cache_receipt_native_role"),
                "cache_tree_sha256": evidence.canonical_json_sha256(cache_files),
                "tensor_audit_status": "pass",
                "portable_paths": True,
                "problems": [],
            },
        )
        return gate, [("cache_receipt", receipt)]

    def record_all_stages(self, root: Path, *, accepted_count: int = 10) -> None:
        gate, artifacts = self.make_rectification(root)
        self.record(root, "rectification", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_canonical(root)
        self.record(root, "canonical_81f", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_comparison(root)
        self.record(root, "canonical_compare", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_qa(root, accepted_count=accepted_count)
        self.record(root, "qa_reviewed", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_caption(root)
        self.record(root, "caption", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_cache(root)
        cache_payload = self.root / f"{root.name}-cache-generation"
        self.record(root, "cache", cache_payload, gate, artifacts)

    def test_ordered_chain_finalizes_as_non_authorizing_index(self) -> None:
        root = self.initialize("evidence-pass")
        self.record_all_stages(root)
        final = evidence.finalize_evidence(argparse.Namespace(evidence_root=root))
        self.assertEqual(final["status"], "pass")
        self.assertEqual(final["authority"], "e2e_evidence_index")
        self.assertFalse(final["promotion_authorized"])
        self.assertFalse(final["promotion_eligible_for_owner_review"])
        self.assertEqual(final["independent_gate_authority"], "retained_by_each_stage_gate")
        self.assertEqual(len(final["stage_receipts"]), len(evidence.STAGE_ORDER))
        self.assertEqual(
            final["rectifier_compare10_selection"]["sha256"],
            evidence.RECTIFIER_COMPARE10_SELECTION_SHA256,
        )

    def test_live_artifact_tamper_blocks_finalization(self) -> None:
        root = self.initialize("evidence-tamper")
        self.record_all_stages(root)
        artifact = self.stage_files[(root, "caption", "caption_manifest")]
        with artifact.open("a", encoding="utf-8") as handle:
            handle.write('{"tampered":true}\n')
        with self.assertRaisesRegex(RuntimeError, "changed after sealing"):
            evidence.finalize_evidence(argparse.Namespace(evidence_root=root))

    def test_ten_selected_eight_accepted_scope_flows(self) -> None:
        root = self.initialize("evidence-accepted-subset")
        self.record_all_stages(root, accepted_count=8)
        final = evidence.finalize_evidence(argparse.Namespace(evidence_root=root))
        self.assertEqual(final["data_outcome"], "pass_with_rejections")
        self.assertEqual(final["selected_count"], 10)
        self.assertEqual(final["accepted_count"], 8)
        self.assertEqual(final["rejected_count"], 2)

    def test_minimal_fake_gate_cannot_be_recorded(self) -> None:
        root = self.initialize("minimal-gate")
        payload = self.prepare(root, "rectification")
        stage_root = payload / "fake"
        stage_root.mkdir()
        manifest = stage_root / "manifest.jsonl"
        summary = stage_root / "summary.json"
        gate = stage_root / "gate.json"
        write_jsonl(manifest, [{"dummy": True}])
        write_json(summary, {"dummy": True})
        write_json(gate, {"status": "pass", "rectified_count": 10})
        with self.assertRaisesRegex(RuntimeError, "rectification gate mismatch"):
            self.record(
                root,
                "rectification",
                payload,
                gate,
                [("rectification_manifest", manifest), ("rectification_adapter_summary", summary)],
            )

    def test_cross_release_gate_cannot_be_recorded(self) -> None:
        root = self.initialize("cross-release")
        gate, artifacts = self.make_rectification(
            root, gate_mutation={"release_id": "another-release"}
        )
        with self.assertRaisesRegex(RuntimeError, "rectification gate mismatch for release_id"):
            self.record(root, "rectification", self.payloads[root], gate, artifacts)

    def test_cross_shard_gate_cannot_be_recorded(self) -> None:
        root = self.initialize("cross-shard")
        gate, artifacts = self.make_rectification(
            root, gate_mutation={"shard_id": "another-shard"}
        )
        with self.assertRaisesRegex(RuntimeError, "rectification gate mismatch for shard_id"):
            self.record(root, "rectification", self.payloads[root], gate, artifacts)

    def test_wrong_candidate_manifest_hash_cannot_be_recorded(self) -> None:
        root = self.initialize("wrong-manifest-hash")
        gate, artifacts = self.make_rectification(
            root, gate_mutation={"candidate_manifest_sha256": "f" * 64}
        )
        with self.assertRaisesRegex(RuntimeError, "candidate_manifest_sha256"):
            self.record(root, "rectification", self.payloads[root], gate, artifacts)

    def test_dummy_required_artifact_cannot_be_recorded(self) -> None:
        root = self.initialize("dummy-artifact")
        gate, artifacts = self.make_rectification(root)
        manifest = artifacts[0][1]
        write_jsonl(manifest, [{"dummy": True}])
        with self.assertRaisesRegex(RuntimeError, "count differs|identity"):
            self.record(root, "rectification", self.payloads[root], gate, artifacts)

    def test_qa_cannot_skip_canonical_comparison(self) -> None:
        root = self.initialize("missing-comparison")
        gate, artifacts = self.make_rectification(root)
        self.record(root, "rectification", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_canonical(root)
        self.record(root, "canonical_81f", self.payloads[root], gate, artifacts)
        with self.assertRaisesRegex(RuntimeError, "next=canonical_compare"):
            evidence.prepare_stage(
                argparse.Namespace(
                    evidence_root=root,
                    stage="qa_reviewed",
                    payload_workspace=self.payloads[root],
                    payload_workspace_mode="shared_shard",
                    generation_id=None,
                )
            )

    def test_failed_canonical_comparison_cannot_be_recorded(self) -> None:
        root = self.initialize("failed-comparison")
        gate, artifacts = self.make_rectification(root)
        self.record(root, "rectification", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_canonical(root)
        self.record(root, "canonical_81f", self.payloads[root], gate, artifacts)
        gate, artifacts = self.make_comparison(root, status="fail")
        with self.assertRaisesRegex(RuntimeError, "canonical comparison report mismatch"):
            self.record(root, "canonical_compare", self.payloads[root], gate, artifacts)

    def test_wrong_fixed_cohort_order_is_rejected(self) -> None:
        rows, _ = evidence.read_jsonl_snapshot(self.candidates)
        rows[0], rows[1] = rows[1], rows[0]
        write_jsonl(self.candidates, rows)
        plan = json.loads(self.release_plan.read_text(encoding="utf-8"))
        plan["shards"][0]["manifest_sha256"] = evidence.sha256_file(self.candidates)
        self.release_plan.write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(
            RuntimeError, "release_order|frozen fixed cohort"
        ):
            self.initialize("wrong-cohort-order")

    def test_controller_rejects_non_compare10_profile(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "only acceptance_profile=rectifier_compare10"):
            evidence.validate_controller_profile(
                {
                    "profile_id": "production",
                    "expected_clips": 5000,
                }
            )

    def test_prepare_reuses_bound_shared_workspace(self) -> None:
        root = self.initialize("shared-workspace")
        payload = self.payloads[root]
        plan = json.loads((root / "orchestration_plan.json").read_text(encoding="utf-8"))
        expected = evidence.standard_payload_workspace_identity(plan)
        evidence.verify_workspace_identity(payload, expected)
        prepared = evidence.prepare_stage(
            argparse.Namespace(
                evidence_root=root,
                stage="rectification",
                payload_workspace=payload,
                payload_workspace_mode="shared_shard",
                generation_id=None,
            )
        )
        self.assertEqual(prepared["payload_workspace_identity"], expected)

    def test_sealed_evidence_is_pathless(self) -> None:
        root = self.initialize("pathless")
        self.record_all_stages(root)
        evidence.finalize_evidence(argparse.Namespace(evidence_root=root))
        for sealed in (
            root / "orchestration_plan.json",
            root / "e2e_envelope.json",
            *sorted((root / "receipts" / "stages").glob("*.json")),
            *sorted((root / "preparations").glob("*.json")),
            *sorted((root / "sealed_stage_envelopes").glob("*.json")),
        ):
            payload = json.loads(sealed.read_text(encoding="utf-8"))
            self.assertNotIn(str(self.root.resolve()), json.dumps(payload, sort_keys=True))

    def test_new_evidence_runtimes_have_no_delete_move_or_transfer_calls(self) -> None:
        banned_attributes = {
            ("os", "remove"),
            ("os", "unlink"),
            ("shutil", "rmtree"),
            ("shutil", "move"),
        }
        banned_commands = {"rm", "rclone", "rsync", "scp", "aws", "gcloud", "gsutil"}
        for name in (
            "build_rectification_manifest.py",
            "downstream_evidence.py",
            "compare_canonical_outputs.py",
        ):
            path = MODULE_ROOT / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name):
                        self.assertNotIn(
                            (node.func.value.id, node.func.attr), banned_attributes
                        )
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    token = node.value.strip().split(maxsplit=1)[0] if node.value.strip() else ""
                    self.assertNotIn(token, banned_commands)


if __name__ == "__main__":
    unittest.main()
