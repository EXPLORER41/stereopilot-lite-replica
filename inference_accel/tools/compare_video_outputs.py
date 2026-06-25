#!/usr/bin/env python3
"""Compare two generated videos frame-by-frame.

This is meant for inference-acceleration validation: if an optimized attention
backend is visually equivalent to the native backend, the metrics should stay
high (PSNR/SSIM) and low (MAE/RMSE).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two mp4 outputs")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    ref_frames = read_frames(args.reference)
    cand_frames = read_frames(args.candidate)
    n = min(len(ref_frames), len(cand_frames))
    if n == 0:
        raise RuntimeError("No comparable frames were decoded.")

    maes: list[float] = []
    rmses: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    max_abs: list[float] = []
    for ref, cand in zip(ref_frames[:n], cand_frames[:n]):
        diff = ref - cand
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff * diff)))
        psnr = float("inf") if rmse == 0 else float(20 * math.log10(255.0 / rmse))
        maes.append(mae)
        rmses.append(rmse)
        psnrs.append(psnr)
        ssims.append(ssim_gray(ref, cand))
        max_abs.append(float(np.max(np.abs(diff))))

    worst = int(np.argmax(maes))
    result = {
        "reference": str(args.reference),
        "candidate": str(args.candidate),
        "reference_frames": len(ref_frames),
        "candidate_frames": len(cand_frames),
        "compared_frames": n,
        "frame_shape": list(ref_frames[0].shape),
        "mean_mae_pixel": float(np.mean(maes)),
        "max_frame_mae_pixel": float(np.max(maes)),
        "worst_frame_index": worst,
        "mean_rmse_pixel": float(np.mean(rmses)),
        "mean_psnr_db": float(np.mean(psnrs)),
        "min_psnr_db": float(np.min(psnrs)),
        "mean_ssim_gray": float(np.mean(ssims)),
        "min_ssim_gray": float(np.min(ssims)),
        "mean_max_abs_pixel": float(np.mean(max_abs)),
        "max_abs_pixel_any_frame": float(np.max(max_abs)),
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
