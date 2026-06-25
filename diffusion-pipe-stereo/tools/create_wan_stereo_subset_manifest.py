#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path


def collect_pairs(right_dirs: list[Path], left_dirs: list[Path], domain_label: str):
    rows = []
    for right_dir, left_dir in zip(right_dirs, left_dirs):
        right_dir = right_dir.resolve()
        left_dir = left_dir.resolve()
        for right_mp4 in sorted(right_dir.glob("*.mp4")):
            stem = right_mp4.stem
            left_mp4 = left_dir / f"{stem}.mp4"
            caption = right_dir / f"{stem}.txt"
            if left_mp4.exists() and caption.exists():
                rows.append(
                    {
                        "stem": stem,
                        "right_path": str(right_mp4.resolve()),
                        "left_path": str(left_mp4.resolve()),
                        "caption_path": str(caption.resolve()),
                        "domain_label": domain_label,
                        "right_dir": str(right_dir),
                        "left_dir": str(left_dir),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Create a fixed-seed subset manifest for wan_stereo left/right video training."
    )
    parser.add_argument("--right-dir", action="append", type=Path, required=True)
    parser.add_argument("--left-dir", action="append", type=Path, required=True)
    parser.add_argument("--domain-label", required=True, choices=["parallel", "converged"])
    parser.add_argument("--sample-count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if len(args.right_dir) != len(args.left_dir):
        raise SystemExit("--right-dir and --left-dir counts must match")

    rows = collect_pairs(args.right_dir, args.left_dir, args.domain_label)
    if len(rows) < args.sample_count:
        raise SystemExit(f"not enough valid pairs: have {len(rows)}, need {args.sample_count}")

    rng = random.Random(args.seed)
    selected = rng.sample(rows, args.sample_count)
    selected.sort(key=lambda row: (row["right_dir"], row["stem"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_dir = {}
    for row in selected:
        by_dir[row["right_dir"]] = by_dir.get(row["right_dir"], 0) + 1

    print(f"available={len(rows)}")
    print(f"selected={len(selected)}")
    print(f"seed={args.seed}")
    print(f"output={args.output}")
    print("selected_by_right_dir:")
    for right_dir, count in sorted(by_dir.items()):
        print(f"  {count:5d} {right_dir}")


if __name__ == "__main__":
    main()
