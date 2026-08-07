#!/usr/bin/env python3
"""Read-only ShareCaptioner snapshot identity probe.

The probe never edits the snapshot or official source lock.  Its output is a
candidate identity manifest and does not authorize caption execution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from caption_snapshot_identity import build_snapshot_manifest
from contract_utils import atomic_publish_json, is_within


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional fresh manifest path; omit to print JSON only",
    )
    args = parser.parse_args(argv)
    manifest = build_snapshot_manifest(
        args.model_snapshot,
        model_id=args.model_id,
        revision=args.model_revision,
    )
    if args.output is not None:
        snapshot = args.model_snapshot.resolve(strict=True)
        output = args.output.resolve(strict=False)
        if is_within(output, snapshot):
            raise RuntimeError("probe output may not be written inside the model snapshot")
        atomic_publish_json(output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
