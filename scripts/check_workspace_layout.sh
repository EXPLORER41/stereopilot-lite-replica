#!/usr/bin/env bash
set -euo pipefail

required=(
  "README.md"
  "StereoPilot/sample.py"
  "StereoPilot/models/StereoPilot.py"
  "StereoPilot/ckpt/README.md"
  "data/README.md"
  "datasets/README.md"
  "runs/README.md"
  "stereopilot_exports/README.md"
  "diffusion-pipe-stereo/train.py"
  "diffusion-pipe-stereo/models/wan_stereo.py"
  "diffusion-pipe-stereo/tools/prepare_stereo4d_hf_smoke.py"
  "diffusion-pipe-stereo/tools/wan_stereo_dataset_qa.py"
  "diffusion-pipe-stereo/tools/prepare_sharecaptioner_inputs.py"
  "diffusion-pipe-stereo/tools/run_sharecaptioner_direct.py"
  "diffusion-pipe-stereo/tools/apply_sharecaptioner_captions.py"
  "diffusion-pipe-stereo/tools/validate_sharecaptioner_captions.py"
  "diffusion-pipe-stereo/tools/export_wan_stereo_full_model.py"
  "diffusion-pipe-stereo/examples/wan_stereo_dataset.mixed_512_sharecaptioner_3dmovie.toml"
  "diffusion-pipe-stereo/examples/wan_stereo_fullft_mixed_512_fullcycle_from_base.toml"
  "diffusion-pipe-stereo/docs/sharecaptioner_captioning.md"
  "diffusion-pipe-stereo/docs/wan_stereo_fullft.md"
  "docs/reproduction_runbook.md"
  "docs/fullft_alignment_notes.md"
)

missing=0
for p in "${required[@]}"; do
  if [ ! -e "$p" ]; then
    echo "[layout] missing: $p"
    missing=1
  fi
done

if [ "$missing" -ne 0 ]; then
  echo "[layout] FAILED"
  exit 1
fi

echo "[layout] OK"
echo "[layout] expected external artifacts are intentionally absent: weights, data, caches, checkpoints, exports"
