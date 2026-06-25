#!/usr/bin/env python3
"""Run multi-sample StereoPilot VAE acceleration evaluation.

This script is intended to live in inference_accel/tools/.

It calls the benchmark tool in this overlay and uses the repository's
StereoPilot/ directory as the default inference root. Override with
STEREOPILOT_ROOT and STEREOPILOT_DATA_ROOT when using external paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("INFERENCE_ACCEL_ROOT", Path(__file__).resolve().parents[1])).resolve()
OFFICIAL_BASE = Path(os.environ.get("STEREOPILOT_ROOT", REPO_ROOT / "StereoPilot")).resolve()
DATA_ROOT = Path(os.environ.get("STEREOPILOT_DATA_ROOT", REPO_ROOT / "data")).resolve()

CONFIGS = {
    "original_instrumented": {
        "backend": "native",
        "vae_dtype": "fp32",
        "vae_memory_format": "contiguous",
        "compile_vae": "none",
        "compile_mode": "default",
    },
    "optimized": {
        "backend": "sageattention",
        "vae_dtype": "bf16",
        "vae_memory_format": "channels_last_3d",
        "compile_vae": "encoder_decoder",
        "compile_mode": "default",
    },
}

STAGE_KEYS = [
    "preprocess_video_ms",
    "vae_encode_ms",
    "text_encode_ms",
    "transformer_forward_ms",
    "vae_decode_ms",
    "save_video_ms",
]


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame.astype(np.float32))
    cap.release()
    return frames


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    a_gray = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_gray = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1 = 6.5025
    c2 = 58.5225
    kernel = (11, 11)
    sigma = 1.5
    mu1 = cv2.GaussianBlur(a_gray, kernel, sigma)
    mu2 = cv2.GaussianBlur(b_gray, kernel, sigma)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(a_gray * a_gray, kernel, sigma) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b_gray * b_gray, kernel, sigma) - mu2_sq
    sigma12 = cv2.GaussianBlur(a_gray * b_gray, kernel, sigma) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean())


def compare_videos(reference: Path, candidate: Path) -> dict[str, Any]:
    ref_frames = read_frames(reference)
    cand_frames = read_frames(candidate)
    n = min(len(ref_frames), len(cand_frames))
    if n == 0:
        raise RuntimeError(f"No comparable frames: {reference} vs {candidate}")

    maes: list[float] = []
    rmses: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    signed_errors: list[float] = []
    max_abs: list[float] = []
    for ref, cand in zip(ref_frames[:n], cand_frames[:n]):
        diff = cand - ref
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff * diff)))
        psnr = float("inf") if rmse == 0 else float(20 * math.log10(255.0 / rmse))
        maes.append(mae)
        rmses.append(rmse)
        psnrs.append(psnr)
        ssims.append(ssim_gray(ref, cand))
        signed_errors.append(float(np.mean(diff)))
        max_abs.append(float(np.max(np.abs(diff))))

    worst = int(np.argmin(ssims))
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "reference_frames": len(ref_frames),
        "candidate_frames": len(cand_frames),
        "compared_frames": n,
        "frame_shape": list(ref_frames[0].shape),
        "mean_mae_pixel": float(np.mean(maes)),
        "max_frame_mae_pixel": float(np.max(maes)),
        "mean_rmse_pixel": float(np.mean(rmses)),
        "mean_psnr_db": float(np.mean(psnrs)),
        "min_psnr_db": float(np.min(psnrs)),
        "mean_ssim_gray": float(np.mean(ssims)),
        "min_ssim_gray": float(np.min(ssims)),
        "worst_frame_index": worst,
        "mean_signed_error": float(np.mean(signed_errors)),
        "mean_max_abs_pixel": float(np.mean(max_abs)),
        "max_abs_pixel_any_frame": float(np.max(max_abs)),
    }


def visual_stats(video_path: Path) -> dict[str, Any]:
    frames = read_frames(video_path)
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    brightness: list[float] = []
    contrast: list[float] = []
    sharpness: list[float] = []
    temporal: list[float] = []
    prev: np.ndarray | None = None
    for frame in frames:
        gray = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        brightness.append(float(np.mean(gray)))
        contrast.append(float(np.std(gray)))
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        if prev is not None:
            temporal.append(float(np.mean(np.abs(frame - prev))))
        prev = frame
    return {
        "frames": len(frames),
        "brightness": float(np.mean(brightness)),
        "contrast": float(np.mean(contrast)),
        "laplacian_sharpness": float(np.mean(sharpness)),
        "temporal_mae": float(np.mean(temporal)) if temporal else 0.0,
    }


def run(cmd: list[str], cwd: Path, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    print("RUN:", " ".join(cmd), flush=True)
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    output = proc.stdout + f"\n[elapsed_s] {elapsed:.3f}\n"
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")
    print(output[-2000:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def safe_symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def stage_sample(
    sample_id: str,
    group: str,
    source_left: Path,
    source_txt: Path,
    source_gt: Path | None,
    domain_label: int,
    stage_dir: Path,
) -> dict[str, Any]:
    staged_input = stage_dir / f"{sample_id}.mp4"
    staged_txt = stage_dir / f"{sample_id}.txt"
    safe_symlink_or_copy(source_left, staged_input)
    shutil.copy2(source_txt, staged_txt)
    return {
        "id": sample_id,
        "group": group,
        "input": str(staged_input),
        "prompt_txt": str(staged_txt),
        "gt_right": str(source_gt) if source_gt else None,
        "domain_label": domain_label,
        "source_left": str(source_left),
        "source_txt": str(source_txt),
    }


def select_dataset_samples(
    left_dir: Path,
    right_dir: Path,
    group: str,
    domain_label: int,
    random_count: int,
    hard_count: int,
    rng: random.Random,
    stage_dir: Path,
    id_prefix: str,
) -> list[dict[str, Any]]:
    pairs = []
    for left in sorted(left_dir.glob("*.mp4")):
        gt = right_dir / left.name
        txt = right_dir / f"{left.stem}.txt"
        if gt.exists() and txt.exists():
            pairs.append((left, gt, txt))
    if len(pairs) < random_count + hard_count:
        raise RuntimeError(f"Not enough valid samples in {left_dir}: {len(pairs)}")

    random_items = rng.sample(pairs, random_count)
    used = {p[0] for p in random_items}
    hard_items = sorted(
        [p for p in pairs if p[0] not in used],
        key=lambda item: item[0].stat().st_size,
        reverse=True,
    )[:hard_count]

    results = []
    for idx, (left, gt, txt) in enumerate(random_items + hard_items):
        sample_id = f"{id_prefix}_{idx:02d}_{left.stem}"
        subgroup = f"{group}_{'random' if idx < random_count else 'hard'}"
        results.append(stage_sample(sample_id, subgroup, left, txt, gt, domain_label, stage_dir))
    return results


def build_manifest(args: argparse.Namespace, output_root: Path) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    stage_dir = output_root / "staged_inputs"
    manifest: list[dict[str, Any]] = []

    official_dir = OFFICIAL_BASE / "sample"
    official_inputs = sorted(official_dir.glob("sample*.mp4"))[: args.official_count]
    for idx, left in enumerate(official_inputs):
        txt = left.with_suffix(".txt")
        if not txt.exists():
            raise RuntimeError(f"Missing official prompt: {txt}")
        manifest.append(
            stage_sample(
                f"official_{idx:02d}_{left.stem}",
                "official",
                left,
                txt,
                None,
                1,
                stage_dir,
            )
        )

    manifest.extend(
        select_dataset_samples(
            DATA_ROOT / "stereo4d_hf_all_usable_832x480_sharecaptioner/left",
            DATA_ROOT / "stereo4d_hf_all_usable_832x480_sharecaptioner/right",
            "stereo4d_parallel",
            1,
            args.stereo4d_random,
            args.stereo4d_hard,
            rng,
            stage_dir,
            "stereo4d",
        )
    )

    movie_pairs: list[tuple[Path, Path, Path]] = []
    for data_dir in sorted(DATA_ROOT.glob("3dmovie_*_sharecaptioner_84f")):
        if "smoke" in data_dir.name:
            continue
        left_dir = data_dir / "left"
        right_dir = data_dir / "right"
        if not left_dir.exists():
            continue
        for left in sorted(left_dir.glob("*.mp4")):
            gt = right_dir / left.name
            txt = right_dir / f"{left.stem}.txt"
            if gt.exists() and txt.exists():
                movie_pairs.append((left, gt, txt))
    if len(movie_pairs) < args.movie_random + args.movie_hard:
        raise RuntimeError(f"Not enough 3D movie samples: {len(movie_pairs)}")
    random_items = rng.sample(movie_pairs, args.movie_random)
    used = {item[0] for item in random_items}
    hard_items = sorted(
        [item for item in movie_pairs if item[0] not in used],
        key=lambda item: item[0].stat().st_size,
        reverse=True,
    )[: args.movie_hard]
    for idx, (left, gt, txt) in enumerate(random_items + hard_items):
        sample_id = f"movie_{idx:02d}_{left.parent.parent.name}_{left.stem}"
        subgroup = f"3dmovie_converged_{'random' if idx < args.movie_random else 'hard'}"
        manifest.append(stage_sample(sample_id, subgroup, left, txt, gt, 0, stage_dir))

    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_benchmark(
    sample: dict[str, Any],
    config_name: str,
    config: dict[str, str],
    args: argparse.Namespace,
    output_root: Path,
) -> dict[str, Any]:
    sample_dir = output_root / "runs" / sample["id"] / config_name
    cmd = [
        sys.executable,
        "tools/benchmark_inference_vae_dtype.py",
        "--config",
        "toml/infer.toml",
        "--input",
        sample["input"],
        "--output-dir",
        str(sample_dir),
        "--backend",
        config["backend"],
        "--vae-dtype",
        config["vae_dtype"],
        "--vae-memory-format",
        config["vae_memory_format"],
        "--compile-vae",
        config["compile_vae"],
        "--compile-mode",
        config["compile_mode"],
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--frames",
        str(args.frames),
        "--domain-label",
        str(sample["domain_label"]),
        "--seed",
        str(args.seed),
        "--json",
        str(sample_dir / "benchmark.json"),
    ]
    if not args.save_videos:
        cmd.append("--no-save")
    run(cmd, BASE, sample_dir / "run.log")
    data = json.loads((sample_dir / "benchmark.json").read_text())
    output_video = None
    if args.save_videos:
        output_video = sample_dir / Path(sample["input"]).name
    return {
        "sample_id": sample["id"],
        "group": sample["group"],
        "config": config_name,
        "benchmark_json": str(sample_dir / "benchmark.json"),
        "output_video": str(output_video) if output_video else None,
        "data": data,
    }


def run_official_sample(sample: dict[str, Any], output_root: Path) -> Path:
    out_dir = output_root / "official_sample_py" / sample["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/usr/bin/time",
        "-p",
        sys.executable,
        "sample.py",
        "--config",
        "toml/infer.toml",
        "--input",
        sample["input"],
        "--output_folder",
        str(out_dir),
        "--device",
        "cuda:0",
    ]
    run(cmd, OFFICIAL_BASE, out_dir / "run.log")
    output_video = out_dir / Path(sample["input"]).name
    if not output_video.exists():
        raise RuntimeError(f"Official sample.py did not create {output_video}")
    return output_video


def flatten_timing_record(run_record: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    stages = run_record["stage_timings_ms"]
    total_with_save = sum(float(stages.get(key, 0.0)) for key in STAGE_KEYS)
    total_no_save = total_with_save - float(stages.get("save_video_ms", 0.0))
    row = {
        **base,
        "run_index": run_record["run_index"],
        "warmup": run_record["warmup"],
        "total_no_save_ms": total_no_save,
        "total_with_save_ms": total_with_save,
    }
    for key in STAGE_KEYS:
        row[key] = float(stages.get(key, 0.0))
    return row


def aggregate(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "std": None, "p90": None, "nonfinite_count": 0}
    nonfinite_count = sum(0 if math.isfinite(value) else 1 for value in values)
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return {"mean": None, "median": None, "std": None, "p90": None, "nonfinite_count": nonfinite_count}
    values_sorted = sorted(values)
    p90_idx = min(len(values_sorted) - 1, math.ceil(len(values_sorted) * 0.9) - 1)
    return {
        "mean": float(statistics.mean(values)),
        "median": float(statistics.median(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "p90": float(values_sorted[p90_idx]),
        "nonfinite_count": nonfinite_count,
    }


def fmt_float(value: Any, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "inf" if number > 0 else "-inf"
    return f"{number:.{digits}f}{suffix}"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_contact_sheet(sample: dict[str, Any], outputs: dict[str, Path], output_root: Path) -> Path:
    frame_idx = 40
    panels: list[tuple[str, Path]] = [("Left", Path(sample["input"]))]
    if sample.get("gt_right"):
        panels.append(("GT Right", Path(sample["gt_right"])))
    panels.append(("Original", outputs["original_instrumented"]))
    panels.append(("Optimized", outputs["optimized"]))

    images = []
    for label, path in panels:
        frames = read_frames(path)
        img = frames[min(frame_idx, len(frames) - 1)].astype(np.uint8)
        img = cv2.resize(img, (320, 184), interpolation=cv2.INTER_AREA)
        cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
        images.append(img)
    sheet = np.concatenate(images, axis=1)
    out_path = output_root / "contact_sheets" / f"{sample['id']}_f{frame_idx}.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict multi-sample VAE acceleration evaluation")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--official-count", type=int, default=4)
    parser.add_argument("--stereo4d-random", type=int, default=6)
    parser.add_argument("--stereo4d-hard", type=int, default=2)
    parser.add_argument("--movie-random", type=int, default=6)
    parser.add_argument("--movie-hard", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--make-contact-sheets", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    latest_path = BASE / "accel_outputs" / "latest_vae_encdec_multisample.txt"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(str(output_root), encoding="utf-8")

    manifest = build_manifest(args, output_root)
    expected = args.official_count + args.stereo4d_random + args.stereo4d_hard + args.movie_random + args.movie_hard
    if len(manifest) != expected:
        raise RuntimeError(f"Manifest size mismatch: {len(manifest)} != {expected}")

    timing_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    outputs_by_sample: dict[str, dict[str, Path]] = {}
    benchmark_results: list[dict[str, Any]] = []

    sanity_samples = [sample for sample in manifest if sample["group"] == "official"][:2]
    official_sanity_rows = []
    for sample in sanity_samples:
        official_output = run_official_sample(sample, output_root)
        official_sanity_rows.append({"sample_id": sample["id"], "official_sample_py_output": str(official_output)})

    for sample in manifest:
        outputs_by_sample[sample["id"]] = {}
        for config_name, config in CONFIGS.items():
            bench = run_benchmark(sample, config_name, config, args, output_root)
            benchmark_results.append({k: v for k, v in bench.items() if k != "data"})
            data = bench["data"]
            base = {
                "sample_id": sample["id"],
                "group": sample["group"],
                "config": config_name,
                "peak_memory_mb": data.get("peak_memory_mb"),
                "load_model_ms": data.get("load_model_ms"),
                "move_model_ms": data.get("move_model_ms"),
                "compiled_modules": ",".join(data.get("compiled_modules") or []),
            }
            for run_record in data["runs"]:
                timing_rows.append(flatten_timing_record(run_record, base))
            if bench["output_video"]:
                outputs_by_sample[sample["id"]][config_name] = Path(bench["output_video"])
                stats = visual_stats(Path(bench["output_video"]))
                visual_rows.append({"sample_id": sample["id"], "group": sample["group"], "config": config_name, **stats})

    for item in official_sanity_rows:
        sample_id = item["sample_id"]
        if sample_id in outputs_by_sample and "original_instrumented" in outputs_by_sample[sample_id]:
            metrics = compare_videos(Path(item["official_sample_py_output"]), outputs_by_sample[sample_id]["original_instrumented"])
            metric_rows.append({"sample_id": sample_id, "comparison": "official_sample_py_vs_original_instrumented", **metrics})

    for sample in manifest:
        sample_outputs = outputs_by_sample[sample["id"]]
        orig = sample_outputs["original_instrumented"]
        opt = sample_outputs["optimized"]
        metric_rows.append({"sample_id": sample["id"], "group": sample["group"], "comparison": "optimized_vs_original", **compare_videos(orig, opt)})
        gt = sample.get("gt_right")
        if gt:
            metric_rows.append({"sample_id": sample["id"], "group": sample["group"], "comparison": "original_vs_gt", **compare_videos(Path(gt), orig)})
            metric_rows.append({"sample_id": sample["id"], "group": sample["group"], "comparison": "optimized_vs_gt", **compare_videos(Path(gt), opt)})

    contact_sheets = []
    if args.make_contact_sheets:
        chosen = []
        for group_key in ("official", "stereo4d_parallel", "3dmovie_converged"):
            chosen.extend([sample for sample in manifest if sample["group"].startswith(group_key)][:2])
        for sample in chosen:
            contact_sheets.append(str(make_contact_sheet(sample, outputs_by_sample[sample["id"]], output_root)))

    write_csv(output_root / "per_sample_timings.csv", timing_rows)
    write_csv(output_root / "per_sample_metrics.csv", metric_rows)
    write_csv(output_root / "per_sample_visual_stats.csv", visual_rows)
    (output_root / "benchmark_outputs.json").write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")

    non_warm = [row for row in timing_rows if not row["warmup"]]
    summary: dict[str, Any] = {
        "output_root": str(output_root),
        "manifest_count": len(manifest),
        "configs": CONFIGS,
        "contact_sheets": contact_sheets,
        "timing": {},
        "metrics": {},
        "acceptance": {},
    }

    for config_name in CONFIGS:
        rows = [row for row in non_warm if row["config"] == config_name]
        summary["timing"][config_name] = {
            key: aggregate([float(row[key]) for row in rows])
            for key in ["total_no_save_ms", "total_with_save_ms", *STAGE_KEYS]
        }
        peak_values = [float(row["peak_memory_mb"]) for row in rows if row.get("peak_memory_mb") is not None]
        summary["timing"][config_name]["peak_memory_mb"] = aggregate(peak_values)

    orig_mean = summary["timing"]["original_instrumented"]["total_no_save_ms"]["mean"]
    opt_mean = summary["timing"]["optimized"]["total_no_save_ms"]["mean"]
    summary["timing"]["speedup_total_no_save"] = (orig_mean / opt_mean) if orig_mean and opt_mean else None
    for stage in ("vae_encode_ms", "transformer_forward_ms", "vae_decode_ms"):
        o = summary["timing"]["original_instrumented"][stage]["mean"]
        p = summary["timing"]["optimized"][stage]["mean"]
        summary["timing"][f"speedup_{stage}"] = (o / p) if o and p else None

    for comparison in sorted({row["comparison"] for row in metric_rows}):
        rows = [row for row in metric_rows if row["comparison"] == comparison]
        summary["metrics"][comparison] = {
            key: aggregate([float(row[key]) for row in rows if row.get(key) not in (None, "")])
            for key in [
                "mean_psnr_db",
                "mean_ssim_gray",
                "mean_mae_pixel",
                "mean_rmse_pixel",
                "min_ssim_gray",
                "mean_signed_error",
            ]
        }

    fidelity = summary["metrics"].get("optimized_vs_original", {})
    fidelity_pass = (
        (fidelity.get("mean_psnr_db", {}).get("mean") or 0) >= 40.0
        and (fidelity.get("mean_ssim_gray", {}).get("mean") or 0) >= 0.98
        and (fidelity.get("mean_mae_pixel", {}).get("mean") or 999) <= 2.0
        and all(
            row["mean_psnr_db"] >= 38.0 and row["mean_ssim_gray"] >= 0.97
            for row in metric_rows
            if row["comparison"] == "optimized_vs_original"
        )
    )

    original_gt = [row for row in metric_rows if row["comparison"] == "original_vs_gt"]
    optimized_gt = [row for row in metric_rows if row["comparison"] == "optimized_vs_gt"]
    gt_pass = False
    if original_gt and optimized_gt:
        original_by_id = {row["sample_id"]: row for row in original_gt}
        psnr_drops = []
        ssim_drops = []
        mae_ratios = []
        rmse_ratios = []
        for opt_row in optimized_gt:
            base_row = original_by_id[opt_row["sample_id"]]
            psnr_drops.append(base_row["mean_psnr_db"] - opt_row["mean_psnr_db"])
            ssim_drops.append(base_row["mean_ssim_gray"] - opt_row["mean_ssim_gray"])
            mae_ratios.append(opt_row["mean_mae_pixel"] / base_row["mean_mae_pixel"])
            rmse_ratios.append(opt_row["mean_rmse_pixel"] / base_row["mean_rmse_pixel"])
        summary["metrics"]["gt_delta_optimized_minus_original"] = {
            "psnr_drop_db_mean": float(np.mean(psnr_drops)),
            "ssim_drop_mean": float(np.mean(ssim_drops)),
            "mae_ratio_mean": float(np.mean(mae_ratios)),
            "rmse_ratio_mean": float(np.mean(rmse_ratios)),
        }
        gt_pass = (
            float(np.mean(psnr_drops)) <= 0.2
            and float(np.mean(ssim_drops)) <= 0.005
            and float(np.mean(mae_ratios)) <= 1.03
            and float(np.mean(rmse_ratios)) <= 1.03
        )
    summary["acceptance"] = {"fidelity_pass": fidelity_pass, "gt_non_degradation_pass": gt_pass}

    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# VAE Encoder/Decoder Compile + SageAttention Multi-sample Evaluation",
        "",
        f"Output root: `{output_root}`",
        f"Samples: {len(manifest)}",
        "",
        "## Timing Summary",
        "",
        "| Config | total no-save mean (s) | VAE encode (s) | Transformer (s) | VAE decode (s) | peak MB mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for config_name in CONFIGS:
        timing = summary["timing"][config_name]
        lines.append(
            f"| {config_name} | {fmt_float(timing['total_no_save_ms']['mean'] / 1000, 3)} | "
            f"{fmt_float(timing['vae_encode_ms']['mean'] / 1000, 3)} | "
            f"{fmt_float(timing['transformer_forward_ms']['mean'] / 1000, 3)} | "
            f"{fmt_float(timing['vae_decode_ms']['mean'] / 1000, 3)} | "
            f"{fmt_float(timing['peak_memory_mb']['mean'], 1)} |"
        )
    lines.extend(
        [
            "",
            f"Total no-save speedup: {summary['timing']['speedup_total_no_save']:.3f}x",
            f"VAE encode speedup: {summary['timing']['speedup_vae_encode_ms']:.3f}x",
            f"Transformer speedup: {summary['timing']['speedup_transformer_forward_ms']:.3f}x",
            f"VAE decode speedup: {summary['timing']['speedup_vae_decode_ms']:.3f}x",
            "",
            "## Quality Summary",
            "",
        ]
    )
    for comparison, metrics in summary["metrics"].items():
        if not isinstance(metrics, dict) or "mean_psnr_db" not in metrics:
            continue
        lines.append(
            f"- `{comparison}`: PSNR mean {fmt_float(metrics['mean_psnr_db']['mean'], 4, ' dB')}, "
            f"SSIM mean {fmt_float(metrics['mean_ssim_gray']['mean'], 4)}, "
            f"MAE mean {fmt_float(metrics['mean_mae_pixel']['mean'], 4)}, "
            f"RMSE mean {fmt_float(metrics['mean_rmse_pixel']['mean'], 4)}"
        )
    if "gt_delta_optimized_minus_original" in summary["metrics"]:
        d = summary["metrics"]["gt_delta_optimized_minus_original"]
        lines.extend(
            [
                "",
                "## GT Non-degradation Delta",
                "",
                f"- Mean PSNR drop: {d['psnr_drop_db_mean']:.4f} dB",
                f"- Mean SSIM drop: {d['ssim_drop_mean']:.4f}",
                f"- Mean MAE ratio: {d['mae_ratio_mean']:.4f}",
                f"- Mean RMSE ratio: {d['rmse_ratio_mean']:.4f}",
            ]
        )
    lines.extend(
        [
            "",
            "## Acceptance",
            "",
            f"- Fidelity pass: {fidelity_pass}",
            f"- GT non-degradation pass: {gt_pass}",
            "",
            "## Files",
            "",
            "- `manifest.json`",
            "- `per_sample_timings.csv`",
            "- `per_sample_metrics.csv`",
            "- `per_sample_visual_stats.csv`",
            "- `summary.json`",
        ]
    )
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
