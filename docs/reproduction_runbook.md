# Reproduction Runbook: Aligned FullFT Chain

This runbook uses placeholder paths. Replace `/path/to/workspace` with your clone/workspace path.

## 1. Environment

```bash
conda create -n StereoPilot python=3.12 -y
conda activate StereoPilot
python -m pip install -U pip wheel ninja
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
cd /path/to/workspace/diffusion-pipe-stereo
pip install -r requirements.txt
```

Create a separate captioning environment for ShareCaptioner if needed.

## 2. Restore Weights

Place external weights manually:

```text
/path/to/workspace/StereoPilot/ckpt/Wan2.1-T2V-1.3B/
/path/to/workspace/StereoPilot/ckpt/StereoPilot.safetensors
```

## 3. Prepare Captioned Stereo Batches

Use true left/right stereo clips. Put left-eye videos in `left/`; put right-eye videos and matching `.txt` captions in `right/`. Use `domain_label = "parallel"` for Stereo4D-style data and `domain_label = "converged"` for 3D Movie/SBS-style data.

For new 3D Movie data, create a new batch folder each time:

```text
data/3dmovie_sbs_batch002_832x480_sharecaptioner_84f/
  left/
  right/
```

Generate captions from left-eye clips with the ShareCaptioner tools, validate them, then cache that batch separately.

## 4. Build 512 Cache Per Batch

Update `examples/wan_stereo_dataset.mixed_512_sharecaptioner_3dmovie.toml` to include every batch you want to train on. Then run cache generation for the relevant config:

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config examples/wan_stereo_fullft_mixed_512_fullcycle_from_base.toml \
  --cache_only --regenerate_cache
```

Cache is per directory and bucket, for example:

```text
right/cache/wan_stereo/cache_512x288x81/
```

If a new batch is added as a new directory, old batches do not need to be recached.

## 5. Train FullFT Mixed-Domain Cycle Model

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config examples/wan_stereo_fullft_mixed_512_fullcycle_from_base.toml \
  --trust_cache
```

Recommended first aligned smoke: `512x288x81`, `AdamW`, `lr=5e-5`, `cycle_detach=false`, `max_steps=6000`.

## 6. Export And Smoke Inference

```bash
python tools/export_wan_stereo_full_model.py \
  --input /path/to/workspace/runs/<run>/<run-id>/step6000 \
  --output /path/to/workspace/stereopilot_exports/StereoPilot_fullft_mixed_512_step6000.safetensors \
  --reference /path/to/workspace/StereoPilot/ckpt/StereoPilot.safetensors \
  --save-dtype reference
```

Run `StereoPilot/sample.py` with a TOML whose `transformer_path` points to the exported safetensors.
