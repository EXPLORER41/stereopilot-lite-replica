from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


TEST_ROOT = Path(__file__).resolve().parent
MODULE_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

import run_rectifier_compare10 as runner  # noqa: E402
from site_contract_fixture import render_site_contract  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fake_rectifier_source(role: str, fail_first_candidate: bool = False) -> str:
    return f'''#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import sys

ROLE = {role!r}
FAIL_FIRST = {fail_first_candidate!r}
FIRST_CLIP = {runner.FIXED_SELECTION[0]["clip_id"]!r}

parser = argparse.ArgumentParser()
parser.add_argument("--vid", required=True)
parser.add_argument("--npz_folder", required=True)
parser.add_argument("--raw_video_folder", required=True)
parser.add_argument("--output_folder", required=True)
parser.add_argument("--output_hfov", required=True)
parser.add_argument("--output_height")
parser.add_argument("--output_width")
args = parser.parse_args()
print(json.dumps({{
    "role": ROLE,
    "clip_id": args.vid,
    "cwd": os.getcwd(),
    "PATH": os.environ.get("PATH"),
    "PYTHONPATH": os.environ.get("PYTHONPATH"),
    "environment_sha256_is_recorded_by_runner": True,
}}, sort_keys=True))
if ROLE == "candidate" and FAIL_FIRST and args.vid == FIRST_CLIP:
    sys.exit(7)

clip_root = Path(args.output_folder) / args.vid
clip_root.mkdir(parents=True, exist_ok=False)
if ROLE == "reference":
    names = [
        f"{{args.vid}}-left_rectified_832_480_hfov90.mp4",
        f"{{args.vid}}-right_rectified_832_480_hfov90.mp4",
    ]
else:
    if args.output_height != "480" or args.output_width != "832":
        raise RuntimeError("candidate dimensions were not frozen")
    names = [
        f"{{args.vid}}-left_rectified.mp4",
        f"{{args.vid}}-right_rectified.mp4",
    ]
for name in names:
    with (clip_root / name).open("xb") as handle:
        handle.write((ROLE + ":" + args.vid + ":" + name).encode("utf-8"))
'''


FAKE_COMPARE_SOURCE = '''#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--output", required=True)
parser.add_argument("--manifest", required=True)
parser.add_argument("--pipeline-contract", required=True)
parser.add_argument("--official-sources-lock", required=True)
parser.add_argument("--reference-code", required=True)
parser.add_argument("--candidate-code", required=True)
parser.add_argument("--shared-utils", required=True)
parser.add_argument("--generation-evidence", required=True)
parser.add_argument("--ffmpeg", required=True)
parser.add_argument("--ffprobe", required=True)
args, _ = parser.parse_known_args()

def identity(path, role):
    path = Path(path)
    data = path.read_bytes()
    return {"role": role, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

generation = json.loads(Path(args.generation_evidence).read_text(encoding="utf-8"))
pairs = {(item["clip_id"], item["eye"]): item for item in generation["final_eye_pairs"]}
results = []
for row in generation["fixed_cohort"]:
    clip_id = row["clip_id"]
    eyes = {}
    for eye in ("left", "right"):
        pair = pairs[(clip_id, eye)]
        eyes[eye] = {
            "decoded_exact": True,
            "reference_input": {
                "role": "reference_rectifier_output",
                "size": pair["reference"]["size"],
                "sha256": pair["reference"]["sha256"],
            },
            "candidate_input": {
                "role": "candidate_rectifier_output",
                "size": pair["candidate"]["size"],
                "sha256": pair["candidate"]["sha256"],
            },
        }
    results.append({
        "clip_id": clip_id,
        "video_id": row["video_id"],
        "selection_class": row["selection_class"],
        "decoded_exact": True,
        "eyes": eyes,
    })
payload = {
    "schema_version": 3,
    "status": "pass",
    "pipeline_release": generation["pipeline_release"],
    "manifest": identity(args.manifest, "comparison_manifest"),
    "pipeline_contract": identity(args.pipeline_contract, "pipeline_contract"),
    "official_sources_lock": identity(args.official_sources_lock, "official_sources_lock"),
    "reference_code": identity(args.reference_code, "reference_rectifier_code"),
    "candidate_code": identity(args.candidate_code, "candidate_rectifier_code"),
    "shared_utils": identity(args.shared_utils, "shared_rectifier_utils"),
    "generation_evidence": identity(args.generation_evidence, "rectifier_generation_evidence"),
    "generation_run_id": generation["run_id"],
    "ffmpeg": identity(args.ffmpeg, "ffmpeg_decoder"),
    "ffprobe": identity(args.ffprobe, "ffprobe_structure_probe"),
    "matched_reference_implementation": generation["reference_rectifier"]["lock_entry"],
    "matched_candidate_implementation": generation["candidate_rectifier"]["lock_entry"],
    "decoded_exact_clip_count": 10,
    "results": results,
    "test_double": "the production runner fixes this path to compare_rectifier_outputs.py",
}
with Path(args.output).open("x", encoding="utf-8") as handle:
    json.dump(payload, handle, sort_keys=True)
    handle.write("\\n")
print(json.dumps(payload, sort_keys=True))
'''


class Fixture:
    def __init__(self, root: Path, *, fail_first_candidate: bool = False) -> None:
        self.root = root
        self.code = root / "code"
        self.npz = root / "npz"
        self.reference_raw = root / "reference_raw"
        self.candidate_raw = root / "candidate_raw"
        self.output_parent = root / "outputs"
        for path in (
            self.code,
            self.npz,
            self.reference_raw,
            self.candidate_raw,
            self.output_parent,
        ):
            path.mkdir()

        self.reference_code = self.code / "official_rectifier.py"
        self.candidate_code = self.code / "candidate_rectifier.py"
        self.shared_utils = self.code / "utils.py"
        self.fake_compare = root / "compare_rectifier_outputs.py"
        self.reference_code.write_text(
            fake_rectifier_source("reference"), encoding="utf-8"
        )
        self.candidate_code.write_text(
            fake_rectifier_source("candidate", fail_first_candidate), encoding="utf-8"
        )
        self.shared_utils.write_text("# locked shared test utility\n", encoding="utf-8")
        self.fake_compare.write_text(FAKE_COMPARE_SOURCE, encoding="utf-8")

        self.selection = root / "selection.json"
        selection = {
            "schema_version": 1,
            "purpose": "fixed 10-source fresh-run rectifier equivalence cohort",
            "required_native_frames_per_eye": 199,
            "required_native_fps": 30,
            "required_shape": [480, 832, 3],
            "primary_acceptance": "all 3980 decoded RGB24 frames are np.array_equal and all PTS equal i/30",
            "clips": [dict(row) for row in runner.FIXED_SELECTION],
        }
        self.selection.write_text(
            json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        for row in runner.FIXED_SELECTION:
            clip_id = row["clip_id"]
            video_id = row["video_id"]
            np.savez(
                self.npz / f"{clip_id}.npz",
                video_id=np.asarray(video_id),
                timestamps=np.arange(199, dtype=np.int64) * 33333,
            )
            reference = self.reference_raw / f"{video_id}.webm"
            reference.write_bytes(("raw:" + video_id).encode("ascii"))
            os.link(reference, self.candidate_raw / f"{video_id}.mp4")

        self.contract, _ = render_site_contract(root / "site-contract")
        lock = json.loads(
            (MODULE_ROOT / "config" / "official_sources.lock.json").read_text(
                encoding="utf-8"
            )
        )
        lock["rectification"]["approved_implementations"][0][
            "script_sha256"
        ] = sha256(self.reference_code)
        lock["rectification"]["approved_implementations"][1][
            "script_sha256"
        ] = sha256(self.candidate_code)
        lock["rectification"]["completed_equivalence_gates"][0][
            "script_sha256"
        ] = sha256(self.candidate_code)
        lock["pilot_baseline"]["rectify_stereopilot_py_sha256"] = sha256(
            self.candidate_code
        )
        lock["pilot_baseline"]["utils_py_sha256"] = sha256(self.shared_utils)
        lock["rectification"]["approved_implementations"][1]["approval_scope"][
            "shared_utils_sha256"
        ] = sha256(self.shared_utils)
        self.lock = root / "official_sources.lock.json"
        self.lock.write_text(
            json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def argv(self, run_root: Path, *, preflight: bool = False) -> list[str]:
        argv = [
            "--run-root",
            str(run_root),
            "--reference-code",
            str(self.reference_code),
            "--candidate-code",
            str(self.candidate_code),
            "--shared-utils",
            str(self.shared_utils),
            "--npz-root",
            str(self.npz),
            "--reference-raw-root",
            str(self.reference_raw),
            "--candidate-raw-root",
            str(self.candidate_raw),
            "--python",
            sys.executable,
            "--ffmpeg",
            sys.executable,
            "--ffprobe",
            sys.executable,
            "--selection",
            str(self.selection),
            "--pipeline-contract",
            str(self.contract),
            "--official-sources-lock",
            str(self.lock),
        ]
        if preflight:
            argv.append("--preflight-only")
        return argv


FAKE_DISK = shutil._ntuple_diskusage(  # type: ignore[attr-defined]
    400 * runner.GIB, 100 * runner.GIB, 300 * runner.GIB
)


class FixedTenRunnerTests(unittest.TestCase):
    maxDiff = None

    def test_preflight_is_read_only_and_locks_the_exact_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="compare10-preflight-") as directory:
            fixture = Fixture(Path(directory))
            run_root = fixture.output_parent / "acceptance"
            before = sorted(
                path.relative_to(fixture.root).as_posix()
                for path in fixture.root.rglob("*")
            )
            stdout = io.StringIO()
            with mock.patch.object(runner, "COMPARE_SCRIPT", fixture.fake_compare), mock.patch.object(
                runner.shutil, "disk_usage", return_value=FAKE_DISK
            ), contextlib.redirect_stdout(stdout):
                self.assertEqual(runner.main(fixture.argv(run_root, preflight=True)), 0)
            after = sorted(
                path.relative_to(fixture.root).as_posix()
                for path in fixture.root.rglob("*")
            )
            self.assertEqual(before, after)
            self.assertFalse(run_root.exists())
            plan = json.loads(stdout.getvalue())
            self.assertEqual(plan["status"], "preflight_passed")
            self.assertEqual(len(plan["commands"]), 21)
            self.assertEqual(
                [command["arm"] for command in plan["commands"][:10]],
                ["reference"] * 10,
            )
            self.assertEqual(
                [command["arm"] for command in plan["commands"][10:20]],
                ["candidate"] * 10,
            )
            self.assertEqual(plan["commands"][20]["kind"], "exact_comparison")
            self.assertEqual(plan["reserved_output_gib"], 1.0)
            self.assertEqual(plan["preflight_required_free_gib"], 81.0)
            self.assertEqual(
                plan["input_snapshot_before"][0]["npz_semantics"]["timestamp_count"],
                199,
            )
            self.assertFalse(plan["safety"]["delete_allowed"])
            self.assertFalse(plan["safety"]["cloud_transfer_allowed"])

    def test_two_arms_share_environment_then_exact_compare_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="compare10-pass-") as directory:
            fixture = Fixture(Path(directory))
            run_root = fixture.output_parent / "acceptance"
            with mock.patch.object(runner, "COMPARE_SCRIPT", fixture.fake_compare), mock.patch.object(
                runner.shutil, "disk_usage", return_value=FAKE_DISK
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(fixture.argv(run_root)), 0)

            result = json.loads((run_root / "run_result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "pass")
            self.assertEqual(result["completed_sequences"], list(range(1, 22)))
            comparison = json.loads(
                (run_root / "exact_comparison_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(comparison["decoded_exact_clip_count"], 10)
            generation = json.loads(
                (run_root / "generation_receipt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(generation["status"], "generated")
            self.assertEqual(len(generation["rectifier_commands"]), 20)
            self.assertEqual(generation["final_eye_pair_count"], 20)
            self.assertEqual(generation["generated_file_count"], 40)
            envelope = json.loads(
                (run_root / "final_envelope.json").read_text(encoding="utf-8")
            )
            self.assertEqual(envelope["authority"], "sole_promotion_authority")
            self.assertFalse(envelope["promotion_authorized"])
            self.assertTrue(envelope["promotion_eligible_for_owner_review"])
            self.assertEqual(envelope["verification"]["verified_eye_pair_count"], 20)

            receipts = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted((run_root / "receipts").glob("command_*.json"))
            ]
            self.assertEqual(len(receipts), 21)
            self.assertEqual([item["arm"] for item in receipts[:10]], ["reference"] * 10)
            self.assertEqual([item["arm"] for item in receipts[10:20]], ["candidate"] * 10)
            environment_hashes = {item["environment_sha256"] for item in receipts}
            working_directories = {item["cwd"] for item in receipts}
            self.assertEqual(len(environment_hashes), 1)
            self.assertEqual(working_directories, {str(fixture.code.resolve())})
            self.assertTrue((run_root / "receipts" / "inputs_after_reference.json").is_file())
            self.assertTrue((run_root / "receipts" / "inputs_after_candidate.json").is_file())
            self.assertFalse((run_root / "failure.json").exists())

    def test_failure_stops_before_later_candidate_clips_and_preserves_evidence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="compare10-fail-") as directory:
            fixture = Fixture(Path(directory), fail_first_candidate=True)
            run_root = fixture.output_parent / "acceptance"
            with mock.patch.object(runner, "COMPARE_SCRIPT", fixture.fake_compare), mock.patch.object(
                runner.shutil, "disk_usage", return_value=FAKE_DISK
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(runner.CommandFailure, "exit code 7"):
                    runner.main(fixture.argv(run_root))

            self.assertTrue(run_root.is_dir())
            self.assertEqual(len(list((run_root / "reference").iterdir())), 10)
            self.assertEqual(len(list((run_root / "candidate").iterdir())), 0)
            self.assertTrue((run_root / "logs" / "11_candidate_CMwZrkhQ0ck_69969970.log").is_file())
            failed_receipt = json.loads(
                (run_root / "receipts" / "command_11.json").read_text(encoding="utf-8")
            )
            self.assertEqual(failed_receipt["exit_code"], 7)
            failure = json.loads((run_root / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "failed_preserved")
            self.assertFalse(failure["cleanup_attempted"])
            self.assertFalse((run_root / "run_result.json").exists())
            self.assertFalse((run_root / "generation_receipt.json").exists())
            self.assertFalse((run_root / "final_envelope.json").exists())
            self.assertFalse((run_root / "exact_comparison_report.json").exists())


if __name__ == "__main__":
    unittest.main()
