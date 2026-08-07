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

from build_release_plan import (  # noqa: E402
    build_shards,
    group_inventory,
    select_release_groups,
    validate_inventory,
)
import build_release_plan as planner  # noqa: E402
import build_compare10_inventory as compare10_inventory  # noqa: E402
from contract_utils import resolve_release_profile, validate_release_plan  # noqa: E402
from site_contract_fixture import (  # noqa: E402
    PUBLIC_CONTRACT_TEMPLATE,
    render_site_contract,
)


class ReleasePlanTests(unittest.TestCase):
    def fixture(self):
        counts = {"source-a": 2, "source-b": 2, "source-c": 3, "source-d": 1}
        rows = []
        for video_id, count in counts.items():
            for index in range(count):
                rows.append(
                    {
                        "clip_id": f"{video_id}-clip-{index}",
                        "video_id": video_id,
                        "predicted_work_bytes": 10,
                    }
                )
        return rows

    def test_whole_source_selection_hits_exact_target(self):
        rows = validate_inventory(self.fixture(), "predicted_work_bytes", 0)
        groups = group_inventory(rows, "fixed-seed")
        selected = select_release_groups(groups, target=5, minimum=5, maximum=5)
        self.assertEqual(sum(len(items) for _, items in selected), 5)
        selected_ids = {row["clip_id"] for _, items in selected for row in items}
        for video_id, source_rows in groups:
            source_ids = {row["clip_id"] for row in source_rows}
            self.assertTrue(source_ids <= selected_ids or source_ids.isdisjoint(selected_ids))

    def test_shards_never_split_video_id(self):
        rows = validate_inventory(self.fixture(), "predicted_work_bytes", 0)
        groups = group_inventory(rows, "fixed-seed")
        shards = build_shards(groups, max_clips=4, max_sources=2, max_predicted_work_bytes=40)
        ownership = {}
        for shard_index, shard in enumerate(shards):
            self.assertLessEqual(sum(len(items) for _, items in shard), 4)
            self.assertLessEqual(len(shard), 2)
            for video_id, _ in shard:
                self.assertNotIn(video_id, ownership)
                ownership[video_id] = shard_index
        self.assertEqual(set(ownership), {"source-a", "source-b", "source-c", "source-d"})

    def test_selection_is_deterministic(self):
        rows = validate_inventory(self.fixture(), "predicted_work_bytes", 0)
        first = group_inventory(rows, "fixed-seed")
        second = group_inventory(list(reversed(rows)), "fixed-seed")
        self.assertEqual(
            [(video_id, [row["clip_id"] for row in items]) for video_id, items in first],
            [(video_id, [row["clip_id"] for row in items]) for video_id, items in second],
        )

    def test_single_oversize_source_fails_closed(self):
        rows = validate_inventory(self.fixture(), "predicted_work_bytes", 0)
        groups = group_inventory(rows, "fixed-seed")
        with self.assertRaises(RuntimeError):
            build_shards(groups, max_clips=2, max_sources=2, max_predicted_work_bytes=100)

    def test_named_acceptance_profiles_do_not_mutate_production_release(self):
        import tomllib

        contract = tomllib.loads(
            PUBLIC_CONTRACT_TEMPLATE.read_text(encoding="utf-8")
        )
        production = resolve_release_profile(contract, "production")
        compare10 = resolve_release_profile(contract, "rectifier_compare10")
        pilot100 = resolve_release_profile(contract, "pilot100")
        interruption500 = resolve_release_profile(contract, "interruption500")
        self.assertEqual(production["target_accepted_clips"], 5000)
        self.assertEqual(compare10["target_accepted_clips"], 10)
        self.assertEqual(pilot100["target_accepted_clips"], 100)
        self.assertEqual(interruption500["target_accepted_clips"], 500)
        self.assertEqual(compare10["minimum_accepted_clips"], 10)
        self.assertEqual(compare10["maximum_accepted_clips"], 10)

    def test_unknown_or_over_cap_acceptance_profile_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "unknown frozen"):
            resolve_release_profile(
                {"release": {}, "sharding": {}, "acceptance_profiles": {}},
                "not-frozen",
            )
        contract = {
            "release": {
                "target_accepted_clips": 5000,
                "minimum_accepted_clips": 4900,
                "maximum_accepted_clips": 5100,
            },
            "sharding": {
                "max_clips": 100,
                "max_sources": 30,
                "max_predicted_work_bytes": 1000,
            },
            "acceptance_profiles": {
                "bad": {
                    "target_accepted_clips": 10,
                    "minimum_accepted_clips": 10,
                    "maximum_accepted_clips": 10,
                    "max_clips": 101,
                    "max_sources": 1,
                    "max_predicted_work_bytes": 10,
                }
            },
        }
        with self.assertRaisesRegex(RuntimeError, "exceeds production cap"):
            resolve_release_profile(contract, "bad")

    def test_compare10_profile_builds_and_revalidates_an_immutable_plan(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-profile10-") as directory:
            root = Path(directory)
            contract, _ = render_site_contract(root / "site-contract")
            inventory_root = root / "inventory"
            inventory_argv = [
                "build_compare10_inventory.py",
                "--output-dir",
                str(inventory_root),
                "--pipeline-contract",
                str(contract),
            ]
            with mock.patch.object(sys, "argv", inventory_argv), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(compare10_inventory.main(), 0)
            inventory = inventory_root / "candidate_inventory.jsonl"
            output = root / "plan"
            lock = MODULE_ROOT / "config" / "official_sources.lock.json"
            argv = [
                "build_release_plan.py",
                "--inventory",
                str(inventory),
                "--output-dir",
                str(output),
                "--pipeline-contract",
                str(contract),
                "--official-sources-lock",
                str(lock),
                "--release-id",
                "compare10-test",
                "--seed",
                "frozen-test-seed",
                "--acceptance-profile",
                "rectifier_compare10",
            ]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(planner.main(), 0)
            plan_path = output / "release_plan.json"
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(plan["acceptance_profile"], "rectifier_compare10")
            self.assertEqual(plan["inventory_order_policy"], "fixed_selection_order")
            self.assertEqual(
                plan["fixed_selection_sha256"],
                "2433f62072b9c443f13056adf5c814df648c4c935e1eb94e1d3373ff41e3bfd6",
            )
            self.assertEqual(plan["selected_clip_count"], 10)
            self.assertEqual(plan["shard_count"], 1)
            self.assertEqual(plan["shards"][0]["manifest"], "shards/shard-0001.jsonl")
            shard = output / plan["shards"][0]["manifest"]
            bundle = planner.load_pipeline_bundle(contract, lock)
            identity = validate_release_plan(
                plan_path,
                shard,
                bundle["pipeline_release"],
                "compare10-test",
                "shard-0001",
                bundle["contract_sha256"],
                bundle["official_lock_sha256"],
                bundle["contract"],
            )
            self.assertEqual(identity["acceptance_profile"], "rectifier_compare10")

    def test_prior_release_plan_excludes_the_whole_source_scope(self):
        with tempfile.TemporaryDirectory(prefix="stereo4d-prior-release-") as directory:
            root = Path(directory)
            inventory = root / "inventory.jsonl"
            rows = [
                {
                    "clip_id": f"clip-{index:02d}",
                    "video_id": f"source-{index:02d}",
                    "predicted_work_bytes": 1,
                }
                for index in range(20)
            ]
            inventory.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                encoding="utf-8",
            )
            contract, _ = render_site_contract(root / "site-contract")
            contract.write_text(
                contract.read_text(encoding="utf-8")
                + "\n[acceptance_profiles.test10]\n"
                + "target_accepted_clips = 10\n"
                + "minimum_accepted_clips = 10\n"
                + "maximum_accepted_clips = 10\n"
                + "max_clips = 10\n"
                + "max_sources = 10\n"
                + "max_predicted_work_bytes = 8589934592\n",
                encoding="utf-8",
            )
            lock = MODULE_ROOT / "config" / "official_sources.lock.json"

            def build(release_id: str, output: Path, prior: Path | None = None) -> dict:
                argv = [
                    "build_release_plan.py",
                    "--inventory",
                    str(inventory),
                    "--output-dir",
                    str(output),
                    "--pipeline-contract",
                    str(contract),
                    "--official-sources-lock",
                    str(lock),
                    "--release-id",
                    release_id,
                    "--seed",
                    "shared-prefix-seed",
                    "--acceptance-profile",
                    "test10",
                ]
                if prior is not None:
                    argv.extend(("--prior-release-plan", str(prior)))
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(
                    io.StringIO()
                ):
                    self.assertEqual(planner.main(), 0)
                return json.loads((output / "release_plan.json").read_text(encoding="utf-8"))

            first_root = root / "release-a"
            first = build("release-a", first_root)
            second_root = root / "release-b"
            second = build("release-b", second_root, first_root / "release_plan.json")

            first_sources = {
                video_id for shard in first["shards"] for video_id in shard["video_ids"]
            }
            second_sources = {
                video_id for shard in second["shards"] for video_id in shard["video_ids"]
            }
            self.assertTrue(first_sources.isdisjoint(second_sources))
            self.assertEqual(len(first_sources), 10)
            self.assertEqual(len(second_sources), 10)
            self.assertEqual(second["prior_release_plan_count"], 1)
            self.assertEqual(second["excluded_prior_total_clip_count"], 10)
            self.assertEqual(second["post_prior_clip_count"], 10)
            ledger = second_root / second["prior_source_ledger"]
            with ledger.open("a", encoding="utf-8") as handle:
                handle.write(" ")
            bundle = planner.load_pipeline_bundle(contract, lock)
            shard = second_root / second["shards"][0]["manifest"]
            with self.assertRaisesRegex(RuntimeError, "ledger hash differs"):
                validate_release_plan(
                    second_root / "release_plan.json",
                    shard,
                    bundle["pipeline_release"],
                    "release-b",
                    second["shards"][0]["shard_id"],
                    bundle["contract_sha256"],
                    bundle["official_lock_sha256"],
                    bundle["contract"],
                )


if __name__ == "__main__":
    unittest.main()
