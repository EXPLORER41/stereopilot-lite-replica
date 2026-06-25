# Training Replicate Runbook

The current training recipe reproduces the latest mixed-domain FullFT setup: 512x288x81 bucket, fixed-seed 5000 Stereo4D + 5000 3D Movie subset, effective batch size 16 through gradient accumulation, 10 epochs, and full cycle reconstruction loss.

## 1. Caption and validate data

Use the ShareCaptioner tools in `diffusion-pipe-stereo/tools/` to extract frames from left-eye videos, generate captions, apply captions into a clean dataset directory, and validate the resulting `left/*.mp4`, `right/*.mp4`, `right/*.txt` layout.

## 2. Generate subset manifests

Create fixed-seed manifests for balanced training:

```bash
python diffusion-pipe-stereo/tools/create_wan_stereo_subset_manifest.py \
  --right data/stereo4d_hf_all_usable_832x480_sharecaptioner/right \
  --left data/stereo4d_hf_all_usable_832x480_sharecaptioner/left \
  --count 5000 \
  --seed 20260617 \
  --domain-label parallel \
  --output subsets/stereo4d_5k_seed20260617.jsonl
```

Run the same command for the combined 3D Movie directories with `--domain-label converged` and output `subsets/3dmovie_5k_seed20260617.jsonl`.

## 3. Generate or trust cache

For each dataset batch, generate `cache_512x288x81` once. If the cache already exists for the same videos, captions, bucket, and frame count, train with `--trust_cache`.

## 4. Train

Edit the two balanced example TOMLs under `diffusion-pipe-stereo/examples/` to point at your workspace paths, then run:

```bash
cd diffusion-pipe-stereo
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
  --config examples/wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml \
  --trust_cache
```

The intended recipe uses `gradient_accumulation_steps = 16`, `lr = 5e-5`, `stereo_loss_mode = 'cycle_recon'`, `cycle_loss_weight = 0.5`, and `cycle_detach = false`.

## 5. Export and infer

Export a saved `step*/model.safetensors` with `tools/export_wan_stereo_full_model.py`, then load the exported official-format safetensors through `StereoPilot/sample.py` for smoke inference.
