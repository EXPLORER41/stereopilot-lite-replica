# Training Replicate Runbook

> This document preserves the v3 `wan_stereo` shared-backbone recipe. For the
> v4 independent L2R/R2L implementation, use
> [`dual_backbone_training_runbook.md`](dual_backbone_training_runbook.md).

The public default recipe follows the official-aligned 832x480x81 bucket, using a fixed-seed 5000 Stereo4D + 5000 3D Movie subset, effective batch size 16 through gradient accumulation, 10 epochs, AdamW, and full cycle reconstruction loss. A 512x288x81 variant is kept for faster low-cost experiments.

## 1. Prepare external assets

Download the official model checkpoints into the expected paths:

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download KlingTeam/StereoPilot StereoPilot.safetensors --local-dir StereoPilot/ckpt
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir StereoPilot/ckpt/Wan2.1-T2V-1.3B
```

Download the processed dataset release from Google Drive:

```text
Link: https://drive.google.com/drive/folders/1bKKTdAPXoXW0pweWmVxcyxafQJ9Bwopb?usp=drive_link
```

Verify and extract both after-caption / before-cache archives under the repository `data/` directory:

```bash
cd /path/to/downloaded/StereoPilot_release
sha256sum -c stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst.sha256
sha256sum -c 3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst.sha256

mkdir -p /path/to/stereopilot-lite-replica/data
tar -I zstd -xf stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data
tar -I zstd -xf 3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data
```

Expected directories:

```text
data/stereo4d_hf_all_usable_832x480_sharecaptioner/
data/3dmovie_all_832x480_sharecaptioner_84f/
```

> The fixed-seed recipe below intentionally uses the Stereo4D archive and the
> Batch1 3D Movie root above. The expanded 3D Movie release now contains three
> archives and 31,251 clips across seven dataset roots. It is documented in
> [`model_and_data_downloads.md`](model_and_data_downloads.md), together with
> its manifest and seven-directory TOML. Do not point this recipe at the outer
> Batch3 release container or expect it to consume all expanded data without
> regenerating the dataset configuration and subset manifests.

## 2. Create fixed-seed subset manifests

Run from the repository root:

```bash
export WORKSPACE=$(pwd)
mkdir -p subsets

python diffusion-pipe-stereo/tools/create_wan_stereo_subset_manifest.py \
  --right-dir data/stereo4d_hf_all_usable_832x480_sharecaptioner/right \
  --left-dir data/stereo4d_hf_all_usable_832x480_sharecaptioner/left \
  --sample-count 5000 \
  --seed 20260617 \
  --domain-label parallel \
  --output subsets/stereo4d_5k_seed20260617.jsonl

python diffusion-pipe-stereo/tools/create_wan_stereo_subset_manifest.py \
  --right-dir data/3dmovie_all_832x480_sharecaptioner_84f/right \
  --left-dir data/3dmovie_all_832x480_sharecaptioner_84f/left \
  --sample-count 5000 \
  --seed 20260617 \
  --domain-label converged \
  --output subsets/3dmovie_5k_seed20260617.jsonl
```

## 3. Materialize local config files

The example TOMLs use `/path/to/workspace` placeholders. Create local runnable copies before caching or training:

```bash
export WORKSPACE=$(pwd)
mkdir -p local_configs runs stereopilot_exports/fullft

python - <<'PY'
import os
from pathlib import Path

workspace = Path(os.environ["WORKSPACE"]).resolve()
src_dir = workspace / "diffusion-pipe-stereo" / "examples"
dst_dir = workspace / "local_configs"
dst_dir.mkdir(exist_ok=True)

for name in [
    "wan_stereo_dataset.balanced5k_832_ga16.toml",
    "wan_stereo_fullft_balanced5k_832_ga16_10epoch.toml",
    "wan_stereo_dataset.balanced5k_512_ga16.toml",
    "wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml",
]:
    text = (src_dir / name).read_text(encoding="utf-8")
    text = text.replace("/path/to/workspace", str(workspace))
    (dst_dir / name).write_text(text, encoding="utf-8")
    print(dst_dir / name)
PY
```

## 4. Generate cache

Default official-aligned cache:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cd "$WORKSPACE/diffusion-pipe-stereo"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$WORKSPACE/local_configs/wan_stereo_fullft_balanced5k_832_ga16_10epoch.toml" \
  --cache_only --regenerate_cache
```

Optional faster 512 cache for quick experiments:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cd "$WORKSPACE/diffusion-pipe-stereo"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$WORKSPACE/local_configs/wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml" \
  --cache_only --regenerate_cache
```

If the cache already exists for the same videos, captions, bucket, and frame count, train with `--trust_cache`.

## 5. Train

Official-aligned 832 recipe:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cd "$WORKSPACE/diffusion-pipe-stereo"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$WORKSPACE/local_configs/wan_stereo_fullft_balanced5k_832_ga16_10epoch.toml" \
  --trust_cache
```

Fast 512 variant:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cd "$WORKSPACE/diffusion-pipe-stereo"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config "$WORKSPACE/local_configs/wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml" \
  --trust_cache
```

The intended recipe uses `gradient_accumulation_steps = 16`, `lr = 5e-5`, `stereo_loss_mode = 'cycle_recon'`, `cycle_loss_weight = 0.5`, and `cycle_detach = false`.

## 6. Export a full model checkpoint

Replace `RUN_DIR` with the actual timestamped training run directory and choose the saved step you want to export:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cd "$WORKSPACE/diffusion-pipe-stereo"

python tools/export_wan_stereo_full_model.py \
  --input "$WORKSPACE/runs/wan_stereo_fullft_balanced5k_832_ga16_10epoch_from_base/RUN_DIR/step_EPOCH_OR_STEP" \
  --output "$WORKSPACE/stereopilot_exports/fullft/fullft_balanced5k_832_ga16.safetensors" \
  --reference "$WORKSPACE/StereoPilot/ckpt/StereoPilot.safetensors" \
  --save-dtype reference
```

## 7. Smoke inference with official StereoPilot `sample.py`

Create an inference config pointing to the exported full model:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cat > "$WORKSPACE/stereopilot_exports/fullft/infer_fullft_balanced5k_832_ga16.toml" <<EOF
[model]
type = 'stereopilot'
ckpt_path = '$WORKSPACE/StereoPilot/ckpt/Wan2.1-T2V-1.3B'
transformer_path = '$WORKSPACE/stereopilot_exports/fullft/fullft_balanced5k_832_ga16.safetensors'
pretrained_path = '$WORKSPACE/stereopilot_exports/fullft/fullft_balanced5k_832_ga16.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
EOF
```

Then run:

```bash
export WORKSPACE=/path/to/stereopilot-lite-replica
cd "$WORKSPACE/StereoPilot"
CUDA_VISIBLE_DEVICES=0 python sample.py \
  --config "$WORKSPACE/stereopilot_exports/fullft/infer_fullft_balanced5k_832_ga16.toml" \
  --input ./sample/sample1.mp4 \
  --output_folder "$WORKSPACE/stereopilot_exports/fullft/sample1_output" \
  --device cuda:0
```
