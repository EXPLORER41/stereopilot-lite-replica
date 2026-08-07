from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import tomllib
import unittest
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest import mock


MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import build_rectification_manifest as adapter  # noqa: E402


PIPELINE_RELEASE = "stereo4d-prod-v1"
RELEASE_ID = "release-synthetic-2"
SHARD_ID = "shard-synthetic-00000"
RUN_ID = "rectifier-synthetic-2"
REFERENCE_REVISION = "a" * 40
REFERENCE_SHA256 = "b" * 64
CANDIDATE_REVISION = "c" * 40
CANDIDATE_SHA256 = "d" * 64


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def identity(path: Path, role: str) -> dict[str, object]:
    return {
        "role": role,
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "sha256": sha256(path),
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def contains_absolute_path(payload: object) -> bool:
    if isinstance(payload, dict):
        return any(
            contains_absolute_path(key) or contains_absolute_path(value)
            for key, value in payload.items()
        )
    if isinstance(payload, list):
        return any(contains_absolute_path(value) for value in payload)
    if isinstance(payload, str):
        return PurePosixPath(payload).is_absolute() or PureWindowsPath(payload).is_absolute()
    return False


class SyntheticEvidence:
    """Two-clip immutable evidence with the production fixed-run schemas."""

    def __init__(
        self,
        root: Path,
        *,
        source_rectification_width: int = 832,
        selected_lock_hash_mismatch: bool = False,
    ) -> None:
        self.root = root
        self.upstream = root / "upstream"
        self.inputs = root / "inputs"
        self.native = root / "native"
        self.protected = root / "protected"
        for path in (self.upstream, self.inputs, self.native, self.protected):
            path.mkdir()

        rectification = (
            "[rectification]\n"
            "output_hfov = 90\n"
            f"width = {source_rectification_width}\n"
            "height = 480\n"
            "run_in_fresh_clip_directory = true\n"
            "retry_from_raw_and_npz = true\n"
            "reuse_lossy_rectified_equirect_on_retry = false\n"
        )
        self.source_pipeline_contract = root / "pipeline_contract.pre_promotion.toml"
        self.source_pipeline_contract.write_text(
            f'schema_version = 1\npipeline_release = "{PIPELINE_RELEASE}"\n{rectification}',
            encoding="utf-8",
        )
        self.pipeline_contract = root / "pipeline_contract.current.toml"
        self.pipeline_contract.write_text(
            f'schema_version = 1\npipeline_release = "{PIPELINE_RELEASE}"\n'
            "[release]\n"
            "target_accepted_clips = 2\nminimum_accepted_clips = 2\nmaximum_accepted_clips = 2\n"
            "[sharding]\nmax_clips = 2\nmax_sources = 2\nmax_predicted_work_bytes = 100\n"
            "[rectification]\noutput_hfov = 90\nwidth = 832\nheight = 480\n"
            "run_in_fresh_clip_directory = true\nretry_from_raw_and_npz = true\n"
            "reuse_lossy_rectified_equirect_on_retry = false\n"
            "[caption]\ndecode_mode = \"new-downstream-only-mode\"\n",
            encoding="utf-8",
        )
        self.source_contract_sha256 = sha256(self.source_pipeline_contract)
        self.source_lock = root / "official_sources.pending.lock.json"
        self.source_lock.write_text('{"state":"candidate-pending"}\n', encoding="utf-8")
        self.current_lock = root / "official_sources.promoted.lock.json"
        self.current_lock.write_text('{"state":"candidate-promoted"}\n', encoding="utf-8")
        self.contract_sha256 = sha256(self.pipeline_contract)
        self.source_lock_sha256 = sha256(self.source_lock)
        self.current_lock_sha256 = sha256(self.current_lock)
        if self.source_lock_sha256 == self.current_lock_sha256:
            raise AssertionError("synthetic source and promoted locks must differ")

        self.rows = [
            {
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "clip_id": "clip-synthetic-0001",
                "video_id": "video-synthetic-0001",
                "predicted_work_bytes": 1,
                "release_order": 1,
                "source_order_in_shard": 1,
            },
            {
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "clip_id": "clip-synthetic-0002",
                "video_id": "video-synthetic-0002",
                "predicted_work_bytes": 1,
                "release_order": 2,
                "source_order_in_shard": 2,
            },
        ]
        plan_root = root / "plan"
        (plan_root / "shards").mkdir(parents=True)
        self.candidates = plan_root / "shards" / f"{SHARD_ID}.jsonl"
        self.candidates.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in self.rows),
            encoding="utf-8",
        )
        self.release_plan = plan_root / "release_plan.json"
        write_json(
            self.release_plan,
            {
                "schema_version": 1,
                "status": "planned",
                "pipeline_release": PIPELINE_RELEASE,
                "pipeline_contract_sha256": self.contract_sha256,
                "official_sources_lock_sha256": self.current_lock_sha256,
                "release_id": RELEASE_ID,
                "acceptance_profile": "production",
                "target_clips": 2,
                "minimum_clips": 2,
                "maximum_clips": 2,
                "selected_clip_count": 2,
                "selected_source_count": 2,
                "shard_policy": {
                    "max_clips": 2,
                    "max_sources": 2,
                    "max_predicted_work_bytes": 100,
                },
                "shard_count": 1,
                "shards": [
                    {
                        "shard_id": SHARD_ID,
                        "manifest": f"shards/{SHARD_ID}.jsonl",
                        "manifest_sha256": sha256(self.candidates),
                        "clip_count": 2,
                        "source_count": 2,
                        "video_ids": [row["video_id"] for row in self.rows],
                        "predicted_work_bytes": 2,
                    }
                ],
                "payload_operations": [],
                "publish_mode": "disabled",
                "cleanup_mode": "disabled",
            },
        )

        self.reference_rectifier = {
            "role": "reference_rectifier_code",
            "path": str((root / "reference_rectifier.py").resolve()),
            "size": 101,
            "sha256": REFERENCE_SHA256,
            "lock_entry": {
                "implementation_id": "official-synthetic-reference",
                "code_revision": REFERENCE_REVISION,
                "script_sha256": (
                    "e" * 64 if selected_lock_hash_mismatch else REFERENCE_SHA256
                ),
            },
        }
        self.candidate_rectifier = {
            "role": "candidate_rectifier_code",
            "path": str((root / "candidate_rectifier.py").resolve()),
            "size": 202,
            "sha256": CANDIDATE_SHA256,
            "lock_entry": {
                "implementation_id": "pending-synthetic-candidate",
                "code_revision": CANDIDATE_REVISION,
                "script_sha256": CANDIDATE_SHA256,
            },
        }

        inputs: list[dict[str, object]] = []
        pairs: list[dict[str, object]] = []
        results: list[dict[str, object]] = []
        self.reference_paths: dict[tuple[str, str], Path] = {}
        for row_index, row in enumerate(self.rows, start=1):
            clip_id = row["clip_id"]
            video_id = row["video_id"]
            npz = self.inputs / f"{clip_id}.npz"
            npz.write_bytes(f"synthetic-npz:{clip_id}\n".encode("ascii"))
            inputs.append(
                {
                    "clip_id": clip_id,
                    "video_id": video_id,
                    "npz": identity(npz, "source_npz"),
                    "npz_semantics": {
                        "normalized_video_id": video_id,
                        "timestamp_count": 81,
                        "first_timestamp": 0,
                        "last_timestamp": 2_666_667,
                        "timestamps_dtype": "int64",
                        "timestamps_shape": [81],
                        "timestamps_bytes_sha256": hashlib.sha256(
                            f"bytes:{clip_id}".encode("ascii")
                        ).hexdigest(),
                        "timestamps_values_sha256": hashlib.sha256(
                            f"values:{clip_id}".encode("ascii")
                        ).hexdigest(),
                    },
                }
            )

            eye_results: dict[str, object] = {}
            for eye_index, eye in enumerate(("left", "right"), start=1):
                reference = self.native / f"{clip_id}-{eye}-reference.mp4"
                candidate = self.native / f"{clip_id}-{eye}-candidate.mp4"
                reference.write_bytes(
                    f"reference:{row_index}:{eye_index}:{clip_id}\n".encode("ascii")
                )
                candidate.write_bytes(
                    f"candidate:{row_index}:{eye_index}:{clip_id}\n".encode("ascii")
                )
                reference_identity = identity(reference, "reference_rectifier_output")
                candidate_identity = identity(candidate, "candidate_rectifier_output")
                self.reference_paths[(clip_id, eye)] = reference
                pairs.append(
                    {
                        "clip_id": clip_id,
                        "eye": eye,
                        "reference": reference_identity,
                        "candidate": candidate_identity,
                    }
                )
                eye_results[eye] = {
                    "decoded_exact": True,
                    "reference_input": reference_identity,
                    "candidate_input": candidate_identity,
                }
            results.append(
                {
                    "clip_id": clip_id,
                    "video_id": video_id,
                    "decoded_exact": True,
                    "eyes": eye_results,
                }
            )

        self.generation_receipt = self.upstream / "generation_receipt.json"
        write_json(
            self.generation_receipt,
            {
                "schema_version": 1,
                "status": "generated",
                "pipeline_release": PIPELINE_RELEASE,
                "run_id": RUN_ID,
                "pipeline_contract": identity(
                    self.source_pipeline_contract, "pipeline_contract"
                ),
                "official_sources_lock": identity(
                    self.source_lock, "official_sources_lock"
                ),
                "reference_rectifier": self.reference_rectifier,
                "candidate_rectifier": self.candidate_rectifier,
                "input_snapshot_before": inputs,
                "final_eye_pairs": pairs,
            },
        )
        generation_identity = identity(
            self.generation_receipt, "rectifier_generation_receipt"
        )
        self.generation_identity = generation_identity

        self.comparison_report = self.upstream / "exact_comparison_report.json"
        write_json(
            self.comparison_report,
            {
                "schema_version": 3,
                "status": "pass",
                "pipeline_release": PIPELINE_RELEASE,
                "pipeline_contract": identity(
                    self.source_pipeline_contract, "pipeline_contract"
                ),
                "official_sources_lock": identity(
                    self.source_lock, "official_sources_lock"
                ),
                "generation_run_id": RUN_ID,
                "generation_evidence": generation_identity,
                "decoded_exact_clip_count": 2,
                "results": results,
            },
        )
        comparison_identity = identity(
            self.comparison_report, "rectifier_comparison_report"
        )
        self.comparison_identity = comparison_identity

        self.final_envelope = self.upstream / "final_envelope.json"
        write_json(
            self.final_envelope,
            {
                "schema_version": 1,
                "status": "pass",
                "authority": "sole_promotion_authority",
                "promotion_authorized": False,
                "promotion_eligible_for_owner_review": True,
                "run_id": RUN_ID,
                "generation_receipt": generation_identity,
                "comparison_report": comparison_identity,
                "reference_rectifier": self.reference_rectifier,
                "candidate_rectifier": self.candidate_rectifier,
            },
        )
        self.final_identity = identity(
            self.final_envelope, "rectifier_final_envelope"
        )

        self.fake_ffprobe = root / "ffprobe-test-double"
        self.fake_ffprobe.write_bytes(b"synthetic ffprobe identity\n")
        self.bundle = {
            "pipeline_release": PIPELINE_RELEASE,
            "contract_sha256": self.contract_sha256,
            "official_lock_sha256": self.current_lock_sha256,
            "contract": tomllib.loads(self.pipeline_contract.read_text(encoding="utf-8")),
            "approved_rectifiers": [
                {
                    "implementation_id": "official-synthetic-reference",
                    "code_revision": REFERENCE_REVISION,
                    "script_sha256": REFERENCE_SHA256,
                    "approval_basis": "official-upstream-source",
                }
            ],
            "pending_rectifiers": [
                {
                    "implementation_id": "pending-synthetic-candidate",
                    "code_revision": CANDIDATE_REVISION,
                    "script_sha256": CANDIDATE_SHA256,
                }
            ],
            "official_lock": {
                "rectification": {"completed_equivalence_gates": []}
            },
            "protected_roots": [self.protected.resolve()],
        }

    def argv(self, output_dir: Path, arm: str) -> list[str]:
        return [
            "--candidates",
            str(self.candidates),
            "--generation-receipt",
            str(self.generation_receipt),
            "--comparison-report",
            str(self.comparison_report),
            "--final-envelope",
            str(self.final_envelope),
            "--release-plan",
            str(self.release_plan),
            "--output-dir",
            str(output_dir),
            "--release-id",
            RELEASE_ID,
            "--shard-id",
            SHARD_ID,
            "--arm",
            arm,
            "--expected-clips",
            "2",
            "--source-pipeline-contract",
            str(self.source_pipeline_contract),
            "--pipeline-contract",
            str(self.pipeline_contract),
            "--official-sources-lock",
            str(self.current_lock),
        ]

    def fake_resolve_tool(self, _binary: str) -> tuple[Path, dict[str, object]]:
        return self.fake_ffprobe.resolve(), identity(self.fake_ffprobe, "ffprobe")

    @staticmethod
    def fake_probe_video(_path: Path, _ffprobe: Path) -> dict[str, object]:
        pts = [str(Fraction(index, 30)) for index in range(81)]
        return {
            "width": 832,
            "height": 480,
            "fps": "30",
            "decoded_frames": 81,
            "pts": pts,
            "pts_sha256": hashlib.sha256("\n".join(pts).encode("ascii")).hexdigest(),
            "first_pts": pts[0],
            "last_pts": pts[-1],
        }

    def promote_candidate(self) -> None:
        implementation = {
            "implementation_id": "pending-synthetic-candidate",
            "code_revision": CANDIDATE_REVISION,
            "script_sha256": CANDIDATE_SHA256,
            "approval_basis": "owner-approved synthetic equivalence evidence",
        }
        self.bundle["approved_rectifiers"].append(implementation)
        self.bundle["pending_rectifiers"] = []
        self.bundle["official_lock"]["rectification"][
            "completed_equivalence_gates"
        ] = [
            {
                "implementation_id": implementation["implementation_id"],
                "code_revision": implementation["code_revision"],
                "script_sha256": implementation["script_sha256"],
                "status": "passed_and_owner_approved_scoped",
                "run_id": RUN_ID,
                "generation_receipt_sha256": self.generation_identity["sha256"],
                "comparison_report_sha256": self.comparison_identity["sha256"],
                "final_envelope_sha256": self.final_identity["sha256"],
            }
        ]


class RectificationManifestAdapterTests(unittest.TestCase):
    maxDiff = None

    def run_adapter(self, fixture: SyntheticEvidence, argv: list[str]) -> int:
        with mock.patch.object(
            adapter, "load_pipeline_bundle", return_value=fixture.bundle
        ), mock.patch.object(
            adapter, "resolve_tool", side_effect=fixture.fake_resolve_tool
        ), mock.patch.object(
            adapter, "probe_video", side_effect=fixture.fake_probe_video
        ), contextlib.redirect_stdout(io.StringIO()):
            return adapter.main(argv)

    def test_probe_video_uses_integer_pts_times_time_base(self) -> None:
        payload = {
            "streams": [
                {
                    "width": 832,
                    "height": 480,
                    "avg_frame_rate": "30/1",
                    "time_base": "1/15360",
                    "nb_frames": "3",
                    "nb_read_frames": "3",
                }
            ],
            "frames": [
                {
                    "best_effort_timestamp": "0",
                    "best_effort_timestamp_time": "0.000000",
                },
                {
                    "best_effort_timestamp": "512",
                    "best_effort_timestamp_time": "0.033333",
                },
                {
                    "best_effort_timestamp": "1024",
                    "best_effort_timestamp_time": "0.066667",
                },
            ],
        }
        completed = mock.Mock(stdout=json.dumps(payload))
        with mock.patch.object(adapter.subprocess, "run", return_value=completed) as run:
            result = adapter.probe_video(Path("rounded-display-times.mp4"), Path("ffprobe"))

        command = run.call_args.args[0]
        self.assertIn(
            "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames,time_base",
            command,
        )
        self.assertIn("frame=best_effort_timestamp", command)
        self.assertNotIn("frame=best_effort_timestamp_time", command)
        self.assertEqual(result["pts"], ["0", "1/30", "1/15"])
        self.assertEqual(result["first_pts"], "0")
        self.assertEqual(result["last_pts"], "1/15")
        self.assertEqual(
            result["pts_sha256"],
            hashlib.sha256(b"0\n1/30\n1/15").hexdigest(),
        )

    def test_reference_approved_arm_emits_two_row_manifest_and_stage_envelope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-pass-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            fixture.promote_candidate()
            output = fixture.root / "adapter-reference"

            self.assertEqual(
                self.run_adapter(fixture, fixture.argv(output, "reference")), 0
            )

            rows = [
                json.loads(line)
                for line in (output / "rectification_manifest.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["clip_id"] for row in rows], [r["clip_id"] for r in fixture.rows])
            self.assertEqual({row["status"] for row in rows}, {"verified_existing"})
            self.assertEqual(
                {row["implementation_id"] for row in rows},
                {"official-synthetic-reference"},
            )
            self.assertEqual(
                {row["official_code_revision"] for row in rows},
                {REFERENCE_REVISION},
            )
            self.assertEqual({row["rectifier_sha256"] for row in rows}, {REFERENCE_SHA256})
            for row in rows:
                self.assertEqual(row["npz"]["timestamp_count"], 81)
                self.assertEqual(row["left"]["decoded_frames"], 81)
                self.assertEqual(row["right"]["decoded_frames"], 81)
                self.assertEqual(row["left"]["pts_sha256"], row["right"]["pts_sha256"])
                self.assertNotEqual(row["left"]["sha256"], row["right"]["sha256"])
                adapter.rectification_record_identity(row)

            envelope = json.loads(
                (output / "stage_envelope.json").read_text(encoding="utf-8")
            )
            self.assertEqual(envelope["stage"], "rectification")
            self.assertEqual(envelope["status"], "pass")
            self.assertEqual(envelope["clip_count"], 2)
            self.assertEqual(envelope["rectified_count"], 2)
            self.assertEqual(envelope["selected_arm"], "reference")
            self.assertEqual(envelope["implementation"]["script_sha256"], REFERENCE_SHA256)
            self.assertEqual(len(envelope["artifacts"]), 2)
            self.assertEqual(
                envelope["safety"],
                {
                    "delete_attempted": False,
                    "move_attempted": False,
                    "cloud_transfer_attempted": False,
                    "overwrite_allowed": False,
                },
            )
            self.assertEqual(len(list((output / "receipts").glob("*.json"))), 2)
            self.assertFalse((output / "failure.json").exists())
            summary = json.loads(
                (output / "rectification_adapter_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertFalse(contains_absolute_path(summary))
            self.assertFalse(contains_absolute_path(envelope))
            self.assertEqual(summary["acceptance_profile"], "production")
            self.assertEqual(
                summary["release_plan_sha256"], envelope["release_plan_sha256"]
            )
            self.assertEqual(
                summary["source_evidence_lock_sha256"], fixture.source_lock_sha256
            )
            self.assertEqual(
                summary["current_promoted_lock_sha256"],
                fixture.current_lock_sha256,
            )
            self.assertFalse(summary["lock_transition"]["source_and_current_lock_same"])
            self.assertEqual(
                summary["source_evidence_contract_sha256"],
                fixture.source_contract_sha256,
            )
            self.assertEqual(
                summary["current_pipeline_contract_sha256"],
                fixture.contract_sha256,
            )
            self.assertFalse(
                summary["lock_transition"]["source_and_current_contract_same"]
            )
            self.assertIn(
                "caption",
                summary["lock_transition"]["contract_transition"][
                    "changed_top_level_sections"
                ],
            )
            self.assertEqual(
                summary["lock_transition"]["approval_mode"],
                "completed_equivalence_gate",
            )
            self.assertEqual(
                summary["lock_transition"]["transition_implementation"][
                    "implementation_id"
                ],
                "pending-synthetic-candidate",
            )

    def test_pending_candidate_arm_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-pending-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            output = fixture.root / "adapter-candidate"

            with self.assertRaisesRegex(RuntimeError, "not approved by the current lock"):
                self.run_adapter(fixture, fixture.argv(output, "candidate"))

            failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "failed_preserved")
            self.assertFalse(failure["cleanup_attempted"])
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_old_lock_reference_without_transition_gate_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-no-gate-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            output = fixture.root / "adapter-reference-no-gate"

            with self.assertRaisesRegex(
                RuntimeError, "transition is not explained by an approved candidate"
            ):
                self.run_adapter(fixture, fixture.argv(output, "reference"))

            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_selected_code_hash_must_match_its_source_lock_entry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-code-lock-") as directory:
            fixture = SyntheticEvidence(
                Path(directory), selected_lock_hash_mismatch=True
            )
            output = fixture.root / "adapter-code-lock-mismatch"

            with self.assertRaisesRegex(
                RuntimeError, "code hash differs from its source-lock entry"
            ):
                self.run_adapter(fixture, fixture.argv(output, "reference"))

            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_promoted_candidate_accepts_old_source_lock_only_via_anchored_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-promoted-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            fixture.promote_candidate()
            output = fixture.root / "adapter-promoted-candidate"

            self.assertEqual(
                self.run_adapter(fixture, fixture.argv(output, "candidate")), 0
            )
            summary = json.loads(
                (output / "rectification_adapter_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            transition = summary["lock_transition"]
            self.assertEqual(transition["approval_mode"], "completed_equivalence_gate")
            self.assertEqual(
                transition["source_evidence_lock_sha256"], fixture.source_lock_sha256
            )
            self.assertEqual(
                transition["current_promoted_lock_sha256"],
                fixture.current_lock_sha256,
            )
            self.assertNotEqual(
                transition["source_evidence_lock_sha256"],
                transition["current_promoted_lock_sha256"],
            )
            self.assertEqual(
                transition["completed_equivalence_gate"]["run_id"], RUN_ID
            )

    def test_promoted_candidate_rejects_gate_that_does_not_anchor_final_envelope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-bad-gate-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            fixture.promote_candidate()
            fixture.bundle["official_lock"]["rectification"][
                "completed_equivalence_gates"
            ][0]["final_envelope_sha256"] = "f" * 64
            output = fixture.root / "adapter-bad-gate"

            with self.assertRaisesRegex(
                RuntimeError,
                "completed equivalence gate final_envelope_sha256",
            ):
                self.run_adapter(fixture, fixture.argv(output, "candidate"))

            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_downstream_contract_changes_pass_but_rectification_change_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-contract-") as directory:
            fixture = SyntheticEvidence(
                Path(directory), source_rectification_width=831
            )
            fixture.promote_candidate()
            output = fixture.root / "adapter-contract-mismatch"

            with self.assertRaisesRegex(
                RuntimeError, "differ in the frozen rectification scope"
            ):
                self.run_adapter(fixture, fixture.argv(output, "candidate"))

            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_tampered_native_output_is_rejected_before_manifest_publish(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-tamper-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            fixture.promote_candidate()
            output = fixture.root / "adapter-tampered"
            tampered = fixture.reference_paths[(fixture.rows[0]["clip_id"], "left")]
            tampered.write_bytes(tampered.read_bytes() + b"tampered-after-evidence\n")

            with self.assertRaisesRegex(
                RuntimeError, "does not match its upstream envelope"
            ):
                self.run_adapter(fixture, fixture.argv(output, "reference"))

            failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "failed_preserved")
            self.assertIn("does not match its upstream envelope", failure["error"])
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_candidate_manifest_changed_after_release_plan_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-plan-bind-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            output = fixture.root / "adapter-plan-bind"
            with fixture.candidates.open("a", encoding="utf-8") as handle:
                handle.write("\n")

            with self.assertRaisesRegex(RuntimeError, "manifest hash differs"):
                self.run_adapter(fixture, fixture.argv(output, "reference"))

            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "rectification_manifest.jsonl").exists())

    def test_wrong_release_plan_scope_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rectification-adapter-wrong-plan-") as directory:
            fixture = SyntheticEvidence(Path(directory))
            output = fixture.root / "adapter-wrong-plan"
            wrong_plan = json.loads(fixture.release_plan.read_text(encoding="utf-8"))
            wrong_plan["release_id"] = "different-release"
            write_json(fixture.release_plan, wrong_plan)

            with self.assertRaisesRegex(RuntimeError, "release_id mismatch"):
                self.run_adapter(fixture, fixture.argv(output, "reference"))

            self.assertTrue((output / "failure.json").is_file())
            self.assertFalse((output / "rectification_manifest.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
