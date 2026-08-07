from __future__ import annotations

import argparse
import ast
import copy
import sys
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path
from unittest import mock


TEST_ROOT = Path(__file__).resolve().parent
MODULE_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

from cache_dual_81f import (  # noqa: E402
    CacheContractError,
    build_runtime_probe_payload,
    build_cache_command,
    prepare_context,
    render_cache_configs,
    reject_forbidden_config,
    validate_caption_gate_contract,
    validate_cache_pipeline_contract,
    validate_caption_scope,
    validate_cache_root_state,
    validate_runtime_probe_payload,
)
from site_contract_fixture import render_site_contract  # noqa: E402


class CacheDual81FContractTests(unittest.TestCase):
    def test_missing_runtime_packages_are_explicit_and_schema_checked(self):
        payload = build_runtime_probe_payload()
        for package in payload["packages"].values():
            package.update(
                status="missing",
                version=None,
                error_type=None,
                error_sha256=None,
            )
        payload["torch_runtime"] = {
            "status": "missing",
            "error_type": None,
            "error_sha256": None,
        }
        normalized, runtime_python = validate_runtime_probe_payload(
            payload,
            launcher_mode="direct",
            launcher=Path(sys.executable),
        )
        self.assertEqual(runtime_python, Path(sys.executable).resolve(strict=True))
        self.assertEqual(normalized["python"]["sys_executable"], "<runtime:python>")
        self.assertTrue(all(
            record == {
                "status": "missing",
                "version": None,
                "error_type": None,
                "error_sha256": None,
            }
            for record in normalized["packages"].values()
        ))

        malformed = copy.deepcopy(payload)
        malformed["packages"]["datasets"]["version"] = "forged-version"
        with self.assertRaisesRegex(CacheContractError, "missing package semantics"):
            validate_runtime_probe_payload(
                malformed,
                launcher_mode="direct",
                launcher=Path(sys.executable),
            )

    def test_runtime_files_have_no_delete_move_transfer_or_shell_calls(self):
        banned_attributes = {
            ("os", "remove"),
            ("os", "unlink"),
            ("shutil", "rmtree"),
            ("shutil", "move"),
        }
        for filename in ("cache_dual_81f.py", "check_cache_gate_81f.py"):
            path = MODULE_ROOT / filename
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name):
                        self.assertNotIn(
                            (node.func.value.id, node.func.attr),
                            banned_attributes,
                            f"destructive call in {path}:{node.lineno}",
                        )
                    if node.func.attr == "run":
                        for keyword in node.keywords:
                            if keyword.arg == "shell":
                                self.assertNotEqual(
                                    getattr(keyword.value, "value", None),
                                    True,
                                    f"shell=True in {path}:{node.lineno}",
                                )

    def test_command_is_deterministic_and_contains_only_cache_only_controls(self):
        with tempfile.TemporaryDirectory(prefix="cache-command-") as directory:
            root = Path(directory)
            launcher = root / "python"
            train = root / "train.py"
            config = root / "train.toml"
            for path in (launcher, train, config):
                path.write_bytes(b"identity\n")
            kwargs = {
                "launcher_mode": "deepspeed",
                "launcher": launcher,
                "train_script": train,
                "train_config": config,
            }
            first = build_cache_command(**kwargs)
            second = build_cache_command(**kwargs)
            self.assertEqual(first, second)
            command, portable = first
            self.assertIn("--cache_only", command)
            self.assertIn("--num_gpus=1", command)
            for forbidden in (
                "--regenerate_cache",
                "--trust_cache",
                "--i_know_what_i_am_doing",
                "--dump_dataset",
                "--overwrite",
            ):
                self.assertNotIn(forbidden, command)
                self.assertNotIn(forbidden, portable)

    def test_recursive_config_rejects_regenerate_and_trust_even_when_false(self):
        for payload, expected in (
            ({"regenerate_cache": False}, "regenerate_cache"),
            ({"nested": [{"trust-cache": False}]}, "trust-cache"),
        ):
            with self.subTest(payload=payload), self.assertRaisesRegex(
                CacheContractError, expected
            ):
                reject_forbidden_config(payload)

    def test_explicit_forbidden_cli_switches_fail_before_any_input_access(self):
        for flag in ("regenerate_cache", "trust_cache"):
            namespace = argparse.Namespace(**{flag: True})
            with self.subTest(flag=flag), self.assertRaisesRegex(
                CacheContractError, f"forbidden option requested: {flag}"
            ):
                prepare_context(namespace, cache_mode="fresh")

    def test_existing_cache_root_is_rejected_in_fresh_mode(self):
        with tempfile.TemporaryDirectory(prefix="cache-existing-") as directory:
            workspace = Path(directory).resolve()
            cache_root = workspace / "right" / "cache" / "wan_stereo"
            cache_root.mkdir(parents=True)
            with self.assertRaisesRegex(CacheContractError, "already exists"):
                validate_cache_root_state(cache_root, cache_root, workspace, "fresh")

    def test_symlink_cache_root_is_rejected_even_when_target_does_not_exist(self):
        with tempfile.TemporaryDirectory(prefix="cache-symlink-") as directory:
            workspace = Path(directory).resolve()
            cache_root = workspace / "right" / "cache" / "wan_stereo"
            cache_root.parent.mkdir(parents=True)

            original = Path.is_symlink

            def selective_is_symlink(path: Path) -> bool:
                if path == cache_root:
                    return True
                return original(path)

            with mock.patch.object(Path, "is_symlink", selective_is_symlink):
                with self.assertRaisesRegex(RuntimeError, "symlink"):
                    validate_cache_root_state(cache_root, cache_root, workspace, "fresh")

    def test_cache_scope_uses_accepted_count_not_selected_count(self):
        shard_stems = ["clip-01", "clip-02", "clip-03"]
        caption_rows = [
            {"stem": "clip-01", "domain_label": "parallel"},
            {"stem": "clip-03", "domain_label": "parallel"},
        ]
        scope = validate_caption_scope(shard_stems, caption_rows, expected_clips=2)
        self.assertEqual(scope["selected_count"], 3)
        self.assertEqual(scope["accepted_count"], 2)
        self.assertEqual(scope["rejected_count"], 1)
        self.assertEqual(scope["ordered_stems"], ["clip-01", "clip-03"])
        identity = {
            "schema_version": 1,
            "status": "pass",
            "pipeline_release": "stereo4d-prod-v1",
        }
        gate = {
            **identity,
            "selected_count": 3,
            "accepted_count": 2,
            "rejected_count": 1,
            "unresolved_count": 0,
            "caption_count": 2,
        }
        validate_caption_gate_contract(gate, expected_identity=identity, scope=scope)
        bad_gate = dict(gate, accepted_count=3, rejected_count=0)
        with self.assertRaisesRegex(CacheContractError, "accepted_count"):
            validate_caption_gate_contract(bad_gate, expected_identity=identity, scope=scope)

    def test_per_shard_renderer_changes_only_six_path_fields(self):
        with tempfile.TemporaryDirectory(prefix="cache-render-") as directory:
            root = Path(directory).resolve()
            workspace = root / "workspace"
            dataset_root = workspace / "artifacts" / "caption_81f_dataset"
            (dataset_root / "left").mkdir(parents=True)
            (dataset_root / "right").mkdir()
            manifest = workspace / "manifests" / "caption_manifest.jsonl"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"domain_label":"parallel","stem":"clip-01"}\n', encoding="utf-8")
            model_root = root / "model"
            model_root.mkdir()
            dataset_template = root / "dataset.template.toml"
            dataset_template.write_text(
                textwrap.dedent(
                    """
                    # Frozen one-domain derivative of the V4 832 dataset profile.
                    size_buckets = [[832, 480, 81]]
                    num_repeats = 1

                    [[directory]]
                    path = '/frozen/right'
                    control_path = '/frozen/left'
                    domain_label = 'parallel'
                    num_repeats = 1
                    sample_manifest = '/frozen/manifest.jsonl'
                    """
                ).lstrip(),
                encoding="utf-8",
            )
            train_template = root / "train.template.toml"
            train_template.write_text(
                textwrap.dedent(
                    """
                    output_dir = '/frozen/output'
                    dataset = '/frozen/dataset.toml'
                    seed = 20260726
                    gradient_accumulation_steps = 16
                    caching_batch_size = 1

                    [model]
                    type = 'wan_stereo_dual'
                    ckpt_path = '/frozen/model'
                    dtype = 'bfloat16'
                    transformer_dtype = 'bfloat16'
                    cache_text_embeddings = true
                    domain_label = 'parallel'

                    [optimizer]
                    type = 'AdamW'
                    lr = 5e-5
                    """
                ).lstrip(),
                encoding="utf-8",
            )
            config_root = workspace / "configs" / "cache_dual_81f" / "shard-0001"
            dataset_config = config_root / "dataset.toml"
            train_config = config_root / "train.toml"
            kwargs = {
                "dataset_template_path": dataset_template,
                "train_template_path": train_template,
                "dataset_config_path": dataset_config,
                "train_config_path": train_config,
                "caption_manifest": manifest,
                "caption_dataset_root": dataset_root,
                "workspace": workspace,
                "model_root": model_root,
                "shard_id": "shard-0001",
            }
            first = render_cache_configs(**kwargs)
            second = render_cache_configs(**kwargs)
            self.assertEqual(first, second)
            self.assertEqual(first["non_whitelisted_semantic_changes"], 0)
            self.assertEqual(len(first["changed_fields"]), 6)
            dataset = tomllib.loads(dataset_config.read_text(encoding="utf-8"))
            train = tomllib.loads(train_config.read_text(encoding="utf-8"))
            self.assertEqual(dataset["size_buckets"], [[832, 480, 81]])
            self.assertEqual(dataset["directory"][0]["domain_label"], "parallel")
            self.assertEqual(Path(dataset["directory"][0]["path"]), dataset_root / "right")
            self.assertEqual(Path(train["dataset"]), dataset_config)
            self.assertEqual(train["gradient_accumulation_steps"], 16)
            self.assertEqual(train["optimizer"]["type"], "AdamW")
            self.assertEqual(Path(train["model"]["ckpt_path"]), model_root)

    def test_pipeline_cache_contract_and_live_template_hashes_are_frozen(self):
        with tempfile.TemporaryDirectory(prefix="cache-contract-") as directory:
            contract_path, _ = render_site_contract(Path(directory))
            contract = tomllib.loads(contract_path.read_text(encoding="utf-8"))
            validated = validate_cache_pipeline_contract(contract)
            self.assertEqual(validated["bucket"], [832, 480, 81])
            self.assertEqual(validated["model_type"], "wan_stereo_dual")
            self.assertEqual(validated["namespace"], "wan_stereo")
            self.assertTrue(validated["fresh_only"])
            self.assertTrue(validated["cache_text_embeddings"])
            self.assertEqual(
                validated["dataset_template_identity"]["sha256"],
                validated["dataset_template_sha256"],
            )
            self.assertEqual(
                validated["train_template_identity"]["sha256"],
                validated["train_template_sha256"],
            )
            bad = {**contract, "cache": {**contract["cache"], "namespace": "shared"}}
            with self.assertRaisesRegex(CacheContractError, "namespace"):
                validate_cache_pipeline_contract(bad)
            bad_hash = {
                **contract,
                "cache": {**contract["cache"], "dataset_template_sha256": "0" * 64},
            }
            with self.assertRaisesRegex(CacheContractError, "live cache dataset template hash"):
                validate_cache_pipeline_contract(bad_hash)


if __name__ == "__main__":
    unittest.main()
