# Inference Acceleration Runbook

The current inference acceleration path is an overlay on the public StereoPilot inference code. It does not change checkpoints. The main candidate combines SageAttention for transformer attention with BF16 Wan VAE, `channels_last_3d`, and `torch.compile` for both VAE encoder and decoder.

## Install SageAttention

```bash
bash inference_accel/tools/install_sageattention_accel_env.sh
```

Set `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` before running the script if your machine needs custom CUDA paths or architectures.

## Benchmark one sample

```bash
export STEREOPILOT_ROOT=$PWD/StereoPilot
conda activate StereoPilot_accel
python inference_accel/tools/benchmark_inference_vae_dtype.py \
  --config StereoPilot/toml/infer.toml \
  --input StereoPilot/sample/sample1.mp4 \
  --output-dir inference_accel/accel_outputs/sample1_sage_bf16_compile \
  --backend sageattention \
  --vae-dtype bf16 \
  --vae-memory-format channels_last_3d \
  --compile-vae encoder_decoder \
  --repeat 3 \
  --json inference_accel/accel_outputs/sample1_sage_bf16_compile/benchmark.json
```

## Multi-sample evaluation

```bash
export STEREOPILOT_ROOT=$PWD/StereoPilot
export STEREOPILOT_DATA_ROOT=$PWD/data
python inference_accel/tools/run_vae_accel_multisample_eval.py \
  --output-root inference_accel/accel_outputs/vae_encdec_multisample \
  --seed 20260624 \
  --width 832 --height 480 --frames 81 \
  --official-count 4 \
  --stereo4d-random 6 --stereo4d-hard 2 \
  --movie-random 6 --movie-hard 2 \
  --warmup 1 --repeat 3 \
  --save-videos --make-contact-sheets
```

The report separates speed metrics from quality metrics. For samples with right-eye ground truth, compare both original and optimized outputs against GT.
