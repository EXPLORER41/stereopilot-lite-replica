from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock


MODULE_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
sys.path.insert(0, str(MODULE_ROOT))

import cache_dual_81f as cache_stage  # noqa: E402
import check_cache_gate_81f as cache_gate  # noqa: E402
import caption_81f as caption_stage  # noqa: E402
from contract_utils import (  # noqa: E402
    bind_workspace_identity,
    load_pipeline_bundle,
    sha256_file,
    validate_release_plan,
)


PIPELINE_RELEASE = "stereo4d-prod-v1"
RELEASE_ID = "cache-synthetic-r01"
SHARD_ID = "cache-synthetic-shard-0001"
CLIP_ID = "cache-clip-0001"
VIDEO_ID = "cache-source-0001"


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_test_contract(path: Path, protected_root: Path) -> None:
    protected_literal = json.dumps(protected_root.resolve().as_posix())
    path.write_text(
        textwrap.dedent(
            f"""
            schema_version = 1
            pipeline_release = "{PIPELINE_RELEASE}"
            dataset_label = "StereoPilot dual-cache synthetic test"
            source_group_key = "video_id"

            [release]
            target_accepted_clips = 1
            minimum_accepted_clips = 1
            maximum_accepted_clips = 1

            [sharding]
            max_clips = 1
            max_sources = 1
            max_predicted_work_bytes = 1073741824

            [rectification]
            output_hfov = 90
            width = 832
            height = 480
            run_in_fresh_clip_directory = true
            retry_from_raw_and_npz = true
            reuse_lossy_rectified_equirect_on_retry = false

            [canonical]
            fps = 16
            physical_frames = 81
            width = 832
            height = 480
            codec = "libx264"
            crf = 18
            preset = "veryfast"
            pixel_format = "yuv420p"
            output_directory_name = "canonical_832x480_16fps_81f"

            [caption]
            input_eye = "left"
            sampled_frames = 30
            require_final_canonical_input = true
            grid_width = 5
            grid_height = 6
            grid_image_width = 800
            grid_image_height = 600
            hd_num = 16
            dtype = "float16"
            max_new_tokens = 512
            do_sample = false
            temperature = 1.0
            top_p = 0.8
            repetition_penalty = 1.005
            prompt = "Here are a few key frames of a video, discribe this video in detail."
            decode_mode = "in_memory_ffmpeg_mjpeg_q2_equivalent_to_legacy_frame_folder"

            [cache]
            bucket = [832, 480, 81]
            model_type = "wan_stereo_dual"
            namespace = "wan_stereo"
            fresh_only = true
            cache_text_embeddings = true
            dtype = "bfloat16"
            transformer_dtype = "bfloat16"
            domain_label = "parallel"
            dataset_view_role = "artifacts/caption_81f_dataset"
            reserved_namespace_role = "artifacts/caption_81f_dataset/right/cache/wan_stereo"
            dataset_template_role = "config/cache_dataset_stereo4d_832_81f.template.toml"
            dataset_template_sha256 = "3270385a4db8d32d93e502b8d09b6dda5120fc6d9113b08f60973ddd89a6f889"
            train_template_role = "config/cache_train_stereo4d_dual_832_ga16_adamw.template.toml"
            train_template_sha256 = "cdb988b4b04a86a94f4e6ab073024a770f0879ef024d27131fc2299674401c36"

            [storage]
            free_floor_gib = 0.001
            cleanup_policy = "explicit-owner-approval-after-archive-verified"
            cloud_transfer_policy = "explicit-owner-approval"

            [publish]
            mode = "disabled"

            [cleanup]
            mode = "disabled"

            [[protected_roots]]
            path = {protected_literal}
            reason = "synthetic protected evidence"
            """
        ).lstrip(),
        encoding="utf-8",
    )


def write_release_plan(
    path: Path, shard_manifest: Path, contract: Path, official_lock: Path
) -> None:
    payload = {
        "schema_version": 1,
        "status": "planned",
        "pipeline_release": PIPELINE_RELEASE,
        "release_id": RELEASE_ID,
        "pipeline_contract_sha256": sha256_file(contract),
        "official_sources_lock_sha256": sha256_file(official_lock),
        "target_clips": 1,
        "minimum_clips": 1,
        "maximum_clips": 1,
        "selected_clip_count": 1,
        "selected_source_count": 1,
        "shard_policy": {
            "max_clips": 1,
            "max_sources": 1,
            "max_predicted_work_bytes": 1073741824,
        },
        "shard_count": 1,
        "shards": [
            {
                "shard_id": SHARD_ID,
                "manifest": shard_manifest.relative_to(path.parent).as_posix(),
                "manifest_sha256": sha256_file(shard_manifest),
                "clip_count": 1,
                "source_count": 1,
                "video_ids": [VIDEO_ID],
                "predicted_work_bytes": 1,
            }
        ],
        "payload_operations": [],
        "publish_mode": "disabled",
        "cleanup_mode": "disabled",
    }
    write_json(path, payload)


def write_fake_train(path: Path, *, fail: bool) -> None:
    if fail:
        source = r'''
import argparse
import sys
import tomllib
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--cache_only", action="store_true")
args = parser.parse_args()
config = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
dataset = tomllib.loads(Path(config["dataset"]).read_text(encoding="utf-8"))
right = Path(dataset["directory"][0]["path"])
cache_root = right / "cache" / "wan_stereo"
assert cache_root.is_dir()
assert (cache_root / ".cache_stage_reservation.json").is_file()
(cache_root / "partial.bin").write_bytes(b"preserved failure evidence\n")
print("intentional failure after partial cache creation", flush=True)
raise SystemExit(7)
'''
    else:
        source = r'''
import argparse
import hashlib
import io
import json
import sqlite3
import tomllib
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import torch


def write_arrow_dataset(path, rows):
    path.mkdir(parents=True, exist_ok=False)
    table = pa.Table.from_pylist(rows)
    arrow_name = "data-00000-of-00001.arrow"
    with pa.OSFile(str(path / arrow_name), "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    (path / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": arrow_name}]}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (path / "dataset_info.json").write_text("{}\n", encoding="utf-8")


def write_arrow_file(path, rows):
    table = pa.Table.from_pylist(rows)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)


def write_torch_cache(path, fingerprint, rows):
    path.mkdir(parents=True, exist_ok=False)
    payloads = []
    for row in rows:
        buffer = io.BytesIO()
        torch.save(row, buffer)
        payloads.append(buffer.getvalue())
    shard = path / "shard_0.bin"
    with shard.open("xb") as handle:
        for payload in payloads:
            handle.write(payload)
    connection = sqlite3.connect(path / "metadata.db")
    connection.execute("CREATE TABLE fingerprint(value)")
    connection.execute("INSERT INTO fingerprint VALUES (?)", (fingerprint,))
    connection.execute("CREATE TABLE items(shard, shard_index)")
    connection.execute("CREATE TABLE shard_0(offset, size)")
    offset = 0
    for index, payload in enumerate(payloads):
        connection.execute("INSERT INTO items VALUES (0, ?)", (index,))
        connection.execute("INSERT INTO shard_0 VALUES (?, ?)", (offset, len(payload)))
        offset += len(payload)
    connection.commit()
    connection.close()


parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--cache_only", action="store_true")
args = parser.parse_args()
assert args.cache_only
config = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
dataset = tomllib.loads(Path(config["dataset"]).read_text(encoding="utf-8"))
entry = dataset["directory"][0]
right = Path(entry["path"])
left = Path(entry["control_path"])
manifest = Path(entry["sample_manifest"])
stem = json.loads(manifest.read_text(encoding="utf-8").strip())["stem"]
caption = (right / f"{stem}.txt").read_text(encoding="utf-8").strip()
right_media = right / f"{stem}.mp4"
left_media = left / f"{stem}.mp4"
cache_root = right / "cache" / "wan_stereo"
assert cache_root.is_dir()
assert (cache_root / ".cache_stage_reservation.json").is_file()
metadata = cache_root / "metadata"
bucket = cache_root / "cache_832x480x81"
metadata.mkdir(parents=True, exist_ok=False)
bucket.mkdir(parents=True, exist_ok=False)
(metadata / "grouping_keys.json").write_text("[[832, 480, 81]]\n", encoding="utf-8")
intermediate = [{
    "image_spec": [None, str(right_media)],
    "caption_file": str(right / f"{stem}.txt"),
    "mask_file": None,
    "control_file": str(left_media),
    "domain_label": 0,
}]
write_arrow_dataset(metadata / "metadata_intermediate", intermediate)
grouped = [{
    "image_spec": [None, str(right_media)],
    "mask_file": None,
    "caption": [caption],
    "ar_bucket": 832 / 480,
    "size_bucket": [832, 480, 81],
    "is_video": True,
    "control_file": str(left_media),
    "domain_label": 0,
}]
write_arrow_file(metadata / "metadata.arrow", grouped)
write_arrow_dataset(metadata / "grouped_metadata_832x480x81", grouped)
digest = hashlib.sha256()
digest.update(str(manifest).encode("utf-8"))
digest.update(manifest.read_bytes())
fingerprint = digest.hexdigest()[:16]
iteration = [{
    "image_spec": [None, str(right_media)],
    "latents_idx": 0,
    "caption": caption,
    "caption_number": 0,
}]
write_arrow_dataset(bucket / f"iteration_order_subset_{fingerprint}", iteration)
latent = torch.zeros((16, 21, 60, 104), dtype=torch.bfloat16)
embedding = torch.zeros((512, 4096), dtype=torch.bfloat16)
write_torch_cache(
    bucket / "latents",
    "synthetic-latent-fingerprint",
    [{
        "latents": latent,
        "stereo_condition": latent.clone(),
        "image_spec": [None, str(right_media)],
        "mask": None,
        "caption": [caption],
        "domain_label": torch.tensor(0, dtype=torch.int64),
    }],
)
write_torch_cache(
    bucket / "text_embeddings_1",
    "synthetic-text-fingerprint",
    [{
        "text_embeddings": embedding,
        "seq_lens": torch.tensor(4, dtype=torch.int64),
        "image_spec": [None, str(right_media)],
    }],
)
write_torch_cache(
    cache_root / "uncond_text_embeddings_1",
    "synthetic-unconditional-fingerprint",
    [{
        "text_embeddings": embedding.clone(),
        "seq_lens": torch.tensor(1, dtype=torch.int64),
        "image_spec": [None, None],
    }],
)
print("synthetic dual cache complete", flush=True)
'''
    path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")


class CacheFixture:
    def __init__(self, root: Path, *, fail: bool):
        self.root = root
        self.workspace = root / "workspace"
        self.plan_root = root / "release"
        self.plan_root.mkdir()
        self.contract = root / "pipeline_contract.toml"
        self.lock = root / "official_sources.lock.json"
        self.protected = root / "protected"
        self.protected.mkdir()
        write_test_contract(self.contract, self.protected)
        self.lock.write_bytes(OFFICIAL_LOCK.read_bytes())

        self.shard_manifest = self.plan_root / "shards" / f"{SHARD_ID}.jsonl"
        write_jsonl(
            self.shard_manifest,
            [
                {
                    "pipeline_release": PIPELINE_RELEASE,
                    "release_id": RELEASE_ID,
                    "shard_id": SHARD_ID,
                    "clip_id": CLIP_ID,
                    "video_id": VIDEO_ID,
                    "predicted_work_bytes": 1,
                    "release_order": 1,
                    "source_order_in_shard": 1,
                }
            ],
        )
        self.release_plan = self.plan_root / "release_plan.json"
        write_release_plan(self.release_plan, self.shard_manifest, self.contract, self.lock)
        bundle = load_pipeline_bundle(self.contract, self.lock)
        plan_identity = validate_release_plan(
            self.release_plan,
            self.shard_manifest,
            PIPELINE_RELEASE,
            RELEASE_ID,
            SHARD_ID,
            bundle["contract_sha256"],
            bundle["official_lock_sha256"],
            bundle["contract"],
        )
        bind_workspace_identity(
            self.workspace,
            cache_stage.workspace_identity(bundle, RELEASE_ID, SHARD_ID, plan_identity),
        )

        self.canonical_root = (
            self.workspace / "artifacts" / "canonical_832x480_16fps_81f"
        )
        pair_root = self.canonical_root / "pairs" / CLIP_ID
        pair_root.mkdir(parents=True)
        for eye in ("left", "right"):
            (self.canonical_root / eye).mkdir(parents=True)
            pair_media = pair_root / f"{eye}.mp4"
            pair_media.write_bytes(f"synthetic-{eye}-mp4\n".encode("utf-8"))
            os.link(pair_media, self.canonical_root / eye / f"{CLIP_ID}.mp4")

        self.caption_dataset_root = (
            self.workspace / "artifacts" / "caption_81f_dataset"
        )
        self.right = self.caption_dataset_root / "right"
        self.left = self.caption_dataset_root / "left"
        self.right.mkdir(parents=True)
        self.left.mkdir(parents=True)
        os.link(
            self.canonical_root / "right" / f"{CLIP_ID}.mp4",
            self.right / f"{CLIP_ID}.mp4",
        )
        os.link(
            self.canonical_root / "left" / f"{CLIP_ID}.mp4",
            self.left / f"{CLIP_ID}.mp4",
        )
        (self.right / f"{CLIP_ID}.txt").write_bytes(
            b"A synthetic parallel stereo clip.\n"
        )
        self.caption_manifest = self.workspace / "manifests" / "cache_caption_manifest.jsonl"
        write_jsonl(
            self.caption_manifest,
            [{"stem": CLIP_ID, "domain_label": "parallel"}],
        )
        self.caption_gate = self.workspace / "gates" / "caption_cache_input.json"
        write_json(
            self.caption_gate,
            {
                "schema_version": 1,
                "status": "pass",
                "pipeline_release": PIPELINE_RELEASE,
                "release_id": RELEASE_ID,
                "shard_id": SHARD_ID,
                "selected_count": 1,
                "accepted_count": 1,
                "rejected_count": 0,
                "unresolved_count": 0,
                "caption_count": 1,
                "caption_manifest_sha256": sha256_file(self.caption_manifest),
                "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
                "release_plan_sha256": plan_identity["release_plan_sha256"],
                "pipeline_contract_sha256": bundle["contract_sha256"],
                "official_sources_lock_sha256": bundle["official_lock_sha256"],
                "dataset_view": cache_stage.audit_caption_dataset_view(
                    workspace=self.workspace,
                    dataset_root=self.caption_dataset_root,
                    ordered_stems=[CLIP_ID],
                    allow_cache_namespace=False,
                )["contract"],
            },
        )

        config_root = self.workspace / "configs" / cache_stage.STAGE / SHARD_ID
        self.dataset_config = config_root / "dataset.toml"
        self.code_root = root / "code"
        self.code_root.mkdir()
        self.train_script = self.code_root / "fake_train.py"
        write_fake_train(self.train_script, fail=fail)
        self.model_root = root / "model"
        self.model_root.mkdir()
        self.model_file = self.model_root / "model.bin"
        self.model_file.write_bytes(b"synthetic-model-identity\n")
        self.train_config = config_root / "train.toml"
        self.environment = self.workspace / "configs" / "environment.json"
        inherited = {
            key: os.environ[key]
            for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH")
            if key in os.environ
        }
        write_json(self.environment, inherited)
        self.cache_root = self.right / "cache" / "wan_stereo"

    def common_argv(self) -> list[str]:
        return [
            "--caption-manifest", str(self.caption_manifest),
            "--caption-gate", str(self.caption_gate),
            "--caption-dataset-root", str(self.caption_dataset_root),
            "--release-plan", str(self.release_plan),
            "--shard-manifest", str(self.shard_manifest),
            "--workspace", str(self.workspace),
            "--release-id", RELEASE_ID,
            "--shard-id", SHARD_ID,
            "--expected-clips", "1",
            "--cache-root", str(self.cache_root),
            "--code-root", str(self.code_root),
            "--train-script", str(self.train_script),
            "--code-file", str(self.train_script),
            "--model-root", str(self.model_root),
            "--model-file", str(self.model_file),
            "--environment-json", str(self.environment),
            "--launcher-mode", "direct",
            "--launcher", sys.executable,
            "--pipeline-contract", str(self.contract),
            "--official-sources-lock", str(self.lock),
        ]

    def stage_argv(self) -> list[str]:
        return self.common_argv() + [
            "--worker-id", "synthetic-worker-01",
            "--timeout-seconds", "120",
        ]


class CacheDual81FE2ETests(unittest.TestCase):
    def test_runtime_probe_ignores_handwritten_version_claims(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-runtime-env-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            environment = json.loads(fixture.environment.read_text(encoding="utf-8"))
            environment.update({
                "PYTHON_VERSION": "forged-python-version",
                "TORCH_VERSION": "forged-torch-version",
                "CUDA_VERSION": "forged-cuda-version",
            })
            write_json(fixture.environment, environment)
            receipt = cache_stage.run_stage(
                cache_stage.parse_args(fixture.stage_argv())
            )
            runtime = receipt["runtime_identity"]
            serialized = json.dumps(runtime, sort_keys=True)
            self.assertEqual(
                runtime["sha256"],
                cache_stage.canonical_json_sha256(runtime["payload"]),
            )
            self.assertNotIn("forged-python-version", serialized)
            self.assertNotIn("forged-torch-version", serialized)
            self.assertNotIn("forged-cuda-version", serialized)
            self.assertEqual(
                runtime,
                receipt["contract"]["execution"]["runtime_identity"],
            )

    def test_runtime_identity_drift_fails_before_cache_execution(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-runtime-drift-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            original_collect = cache_stage.collect_runtime_identity
            call_count = 0

            def drift_after_initial_probe(**kwargs):
                nonlocal call_count
                call_count += 1
                identity, runtime_python = original_collect(**kwargs)
                if call_count > 1:
                    identity = json.loads(json.dumps(identity))
                    identity["payload"]["python"]["version"] += "-drift"
                    identity["sha256"] = cache_stage.canonical_json_sha256(
                        identity["payload"]
                    )
                return identity, runtime_python

            with mock.patch.object(
                cache_stage,
                "collect_runtime_identity",
                side_effect=drift_after_initial_probe,
            ):
                with self.assertRaisesRegex(
                    cache_stage.CacheContractError,
                    "runtime identity changed during cache generation",
                ):
                    cache_stage.run_stage(
                        cache_stage.parse_args(fixture.stage_argv())
                    )
            self.assertFalse(fixture.cache_root.exists())

    def test_cache_root_race_is_rejected_before_training_executes(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-reservation-race-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            original_revalidate = cache_stage.revalidate_context_inputs

            def inject_competing_root(context):
                original_revalidate(context)
                fixture.cache_root.mkdir(parents=True, exist_ok=False)

            with mock.patch.object(
                cache_stage,
                "revalidate_context_inputs",
                side_effect=inject_competing_root,
            ):
                with self.assertRaisesRegex(
                    cache_stage.CacheContractError,
                    "cache root appeared before atomic reservation",
                ):
                    cache_stage.run_stage(
                        cache_stage.parse_args(fixture.stage_argv())
                    )

            self.assertEqual(list(fixture.cache_root.iterdir()), [])
            self.assertFalse(
                (fixture.cache_root / cache_stage.CACHE_RESERVATION_FILE).exists()
            )

    def test_caption_and_cache_dataset_view_seals_are_identical(self):
        with tempfile.TemporaryDirectory(prefix="cache-caption-seal-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            cache_seal = cache_stage.audit_caption_dataset_view(
                workspace=fixture.workspace,
                dataset_root=fixture.caption_dataset_root,
                ordered_stems=[CLIP_ID],
                allow_cache_namespace=False,
            )["contract"]

            def identity(path: Path) -> dict[str, object]:
                return {
                    "role": path.relative_to(fixture.workspace).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "samefile_as_canonical": True,
                }

            caption_path = fixture.right / f"{CLIP_ID}.txt"
            caption_text = caption_path.read_bytes().decode("utf-8")[:-1]
            receipt = {
                "clip_id": CLIP_ID,
                "dataset_view": {
                    "left": identity(fixture.left / f"{CLIP_ID}.mp4"),
                    "right": identity(fixture.right / f"{CLIP_ID}.mp4"),
                },
                "caption": {
                    "role": caption_path.relative_to(fixture.workspace).as_posix(),
                    "size": caption_path.stat().st_size,
                    "sha256": sha256_file(caption_path),
                    "text_sha256": hashlib.sha256(caption_text.encode("utf-8")).hexdigest(),
                },
            }
            self.assertEqual(caption_stage.dataset_view_seal([receipt]), cache_seal)

    def test_success_gate_and_corruption_detection(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-pass-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            source_payload_hashes = {
                eye: sha256_file(fixture.canonical_root / eye / f"{CLIP_ID}.mp4")
                for eye in ("left", "right")
            }
            source_payload_hashes["caption"] = sha256_file(
                fixture.right / f"{CLIP_ID}.txt"
            )
            receipt = cache_stage.run_stage(cache_stage.parse_args(fixture.stage_argv()))
            self.assertEqual(receipt["status"], "complete")
            self.assertEqual(receipt["cache"]["audit"]["expected_count"], 1)
            self.assertEqual(
                receipt["cache"]["audit"]["stem_index_mapping"],
                [{"shard_order_index": 0, "stem": CLIP_ID, "latent_index": 0, "text_index": 0}],
            )
            serialized = json.dumps(receipt, sort_keys=True)
            self.assertNotIn(str(fixture.root), serialized)

            gate_args = cache_gate.parse_args(fixture.common_argv())
            result = cache_gate.run_gate(gate_args)
            self.assertEqual(result["status"], "pass")
            self.assertEqual(
                result["runtime_identity_sha256"],
                receipt["runtime_identity"]["sha256"],
            )
            self.assertEqual(result, cache_gate.run_gate(gate_args))
            for eye in ("left", "right"):
                source = fixture.canonical_root / eye / f"{CLIP_ID}.mp4"
                view = fixture.caption_dataset_root / eye / f"{CLIP_ID}.mp4"
                self.assertTrue(os.path.samefile(source, view))
                self.assertEqual(sha256_file(source), source_payload_hashes[eye])
            caption_view = fixture.right / f"{CLIP_ID}.txt"
            self.assertEqual(sha256_file(caption_view), source_payload_hashes["caption"])

            shard = fixture.cache_root / "cache_832x480x81" / "latents" / "shard_0.bin"
            with shard.open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(RuntimeError, "byte size|changed|mismatch"):
                cache_gate.run_gate(gate_args)

    def test_partial_failure_is_preserved_and_same_generation_cannot_retry(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-fail-") as directory:
            fixture = CacheFixture(Path(directory), fail=True)
            args = cache_stage.parse_args(fixture.stage_argv())
            with self.assertRaisesRegex(cache_stage.CacheContractError, "status 7"):
                cache_stage.run_stage(args)
            partial = fixture.cache_root / "partial.bin"
            self.assertEqual(partial.read_bytes(), b"preserved failure evidence\n")
            failure_path = fixture.workspace / "failures" / cache_stage.STAGE / f"{SHARD_ID}.json"
            failure_bytes = failure_path.read_bytes()
            failure = json.loads(failure_bytes)
            self.assertEqual(failure["status"], "failed_requires_fresh_generation")
            self.assertEqual(failure["retry_policy"], "new_workspace_and_new_generation_only")
            self.assertTrue(failure["partial_cache_files"])

            with self.assertRaisesRegex(
                cache_stage.CacheContractError, "already exists|payload/reserved namespace"
            ):
                cache_stage.run_stage(args)
            self.assertEqual(failure_path.read_bytes(), failure_bytes)
            self.assertEqual(partial.read_bytes(), b"preserved failure evidence\n")

            connection = sqlite3.connect(fixture.workspace / "state.sqlite3")
            try:
                row = connection.execute(
                    "SELECT status, COUNT(*) FROM item_state WHERE stage=? GROUP BY status",
                    (cache_stage.STAGE,),
                ).fetchone()
            finally:
                connection.close()
            self.assertEqual(row, ("failed", 1))

    def test_gate_rejects_unexpected_caption_view_top_level_payload(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-view-scope-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            cache_stage.run_stage(cache_stage.parse_args(fixture.stage_argv()))
            (fixture.right / "unexpected.bin").write_bytes(b"unexpected payload\n")
            with self.assertRaisesRegex(
                RuntimeError, "payload/reserved namespace scope mismatch"
            ):
                cache_gate.run_gate(cache_gate.parse_args(fixture.common_argv()))

    def test_incomplete_caller_selected_code_or_model_files_are_rejected(self):
        for kind in ("code", "model"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(
                prefix=f"cache-e2e-{kind}-tree-"
            ) as directory:
                fixture = CacheFixture(Path(directory), fail=False)
                if kind == "code":
                    (fixture.code_root / "unreported_helper.py").write_text(
                        "VALUE = 1\n", encoding="utf-8"
                    )
                else:
                    (fixture.model_root / "unreported_weight.bin").write_bytes(
                        b"unreported model payload\n"
                    )
                with self.assertRaisesRegex(
                    cache_stage.CacheContractError,
                    f"declared {kind} files do not exactly cover",
                ):
                    cache_stage.run_stage(
                        cache_stage.parse_args(fixture.stage_argv())
                    )

    def test_gate_accepts_real_v4_metadata_layout_and_rejects_extra_metadata(self):
        with tempfile.TemporaryDirectory(prefix="cache-e2e-metadata-layout-") as directory:
            fixture = CacheFixture(Path(directory), fail=False)
            receipt = cache_stage.run_stage(cache_stage.parse_args(fixture.stage_argv()))
            audit = receipt["cache"]["audit"]
            self.assertEqual(audit["metadata_intermediate"]["row_count"], 1)
            self.assertEqual(audit["metadata_arrow"]["row_count"], 1)
            cache_gate.run_gate(cache_gate.parse_args(fixture.common_argv()))
            (fixture.cache_root / "metadata" / "unexpected.arrow").write_bytes(
                b"unexpected metadata payload\n"
            )
            with self.assertRaisesRegex(RuntimeError, "cache metadata root"):
                cache_gate.run_gate(cache_gate.parse_args(fixture.common_argv()))


if __name__ == "__main__":
    unittest.main()
