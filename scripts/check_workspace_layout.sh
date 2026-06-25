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
  "diffusion-pipe-stereo/utils/dataset.py"
  "diffusion-pipe-stereo/tools/create_wan_stereo_subset_manifest.py"
  "diffusion-pipe-stereo/tools/wan_stereo_dataset_qa.py"
  "diffusion-pipe-stereo/tools/prepare_sharecaptioner_inputs.py"
  "diffusion-pipe-stereo/tools/run_sharecaptioner_direct.py"
  "diffusion-pipe-stereo/tools/apply_sharecaptioner_captions.py"
  "diffusion-pipe-stereo/tools/validate_sharecaptioner_captions.py"
  "diffusion-pipe-stereo/tools/export_wan_stereo_full_model.py"
  "diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml"
  "diffusion-pipe-stereo/examples/wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml"
  "diffusion-pipe-stereo/docs/sharecaptioner_captioning.md"
  "inference_accel/README.md"
  "inference_accel/tools/attention_backend_patch.py"
  "inference_accel/tools/benchmark_inference_vae_dtype.py"
  "inference_accel/tools/run_vae_accel_multisample_eval.py"
  "inference_accel/tools/compare_video_outputs.py"
  "inference_accel/tools/profile_stereopilot_inference.py"
  "inference_accel/tools/profile_wan_vae_internal.py"
  "docs/training_replicate_runbook.md"
  "docs/inference_acceleration_runbook.md"
  "docs/data_layout.md"
  "docs/model_and_data_downloads.md"
  "docs/attention_and_vae_accel_notes.md"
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
echo "[layout] external artifacts are intentionally absent: weights, data, caches, checkpoints, exports"
