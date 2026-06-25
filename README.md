# StereoPilot-lite Replica: FullFT + Inference Acceleration

中文版说明请见 [README.zh-CN.md](README.zh-CN.md).

This branch contains a public-safe research framework for reproducing a full-parameter StereoPilot-style training pipeline and evaluating inference acceleration ideas. It intentionally excludes model weights, prepared datasets, caches, checkpoints, generated videos, and experiment outputs.

## What is included

- `diffusion-pipe-stereo/`: full-parameter Wan/StereoPilot training code, mixed-domain stereo loss, ShareCaptioner caption preparation, fixed-seed subset manifests, cache generation, QA, and official-format exporter.
- `StereoPilot/`: public inference skeleton. Download external checkpoints into `StereoPilot/ckpt/` before running inference.
- `inference_accel/`: overlay tools for native/SageAttention benchmarking, BF16 VAE, `channels_last_3d`, VAE encoder/decoder `torch.compile`, VAE profiling, and multi-sample quality checks.
- `docs/`: runbooks for data layout, training replication, model/data placement, and inference acceleration.

## External artifacts to provide yourself

Place checkpoints here:

```text
StereoPilot/ckpt/Wan2.1-T2V-1.3B/
StereoPilot/ckpt/StereoPilot.safetensors
```

Prepared training data should follow:

```text
data/<dataset_name>/
  left/*.mp4
  right/*.mp4
  right/*.txt
  right/cache/wan_stereo/cache_512x288x81/
```

Stereo4D directories use `domain_label = 'parallel'`; 3D Movie directories use `domain_label = 'converged'`.

## Start here

- Training replicate: `docs/training_replicate_runbook.md`
- Inference acceleration: `docs/inference_acceleration_runbook.md`
- Data and checkpoint layout: `docs/data_layout.md`, `docs/model_and_data_downloads.md`
