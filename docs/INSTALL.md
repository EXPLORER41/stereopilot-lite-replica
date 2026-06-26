# Installation Guide for RTX 5090 / CUDA 12.8

This branch uses two required Conda environments for the public training and inference workflows:

| Environment | Required? | Purpose |
|---|---:|---|
| `StereoPilot` | yes | Full-parameter training replicate, cache generation, export, and original `sample.py` inference. |
| `StereoPilot_accel` | yes for acceleration | Inference acceleration: SageAttention, BF16 Wan VAE, `channels_last_3d`, and VAE encoder/decoder `torch.compile`. |
| `share4video` | optional | Only needed if you regenerate ShareCaptioner captions for new videos. The released datasets are already after-caption, so normal reproduction does not need it. |

The versions below are based on the working RTX 5090 machine used for this branch:

```text
GPU: NVIDIA GeForce RTX 5090
Compute capability: 12.0
Torch CUDA: 12.8
Python for training/inference: 3.12.13
Torch: 2.11.0+cu128
Torchvision: 0.26.0+cu128
FlashAttention: 2.8.3
DeepSpeed: 0.18.4
SageAttention: 2.2.0, only in StereoPilot_accel
```

The original public StereoPilot `requirements.txt` mentions older Torch versions. For RTX 5090, use the CUDA 12.8 stack here instead, because Blackwell / SM 12.0 support requires a newer CUDA/PyTorch build.

## 0. System prerequisites

Recommended base system:

```text
Ubuntu 24.04 or another recent Linux distribution
NVIDIA driver with CUDA 12.8 support
CUDA toolkit / nvcc 12.8 available for FlashAttention and SageAttention builds
Conda or Miniconda
git, gcc/g++, ninja, ffmpeg
```

Check the machine:

```bash
nvidia-smi
nvcc --version
```

For RTX 5090 source builds, keep this environment variable available:

```bash
export TORCH_CUDA_ARCH_LIST=12.0
```

If CUDA is installed outside Conda, also set:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
```

## 1. Create the `StereoPilot` environment

This is the default environment for:

- `diffusion-pipe-stereo` training.
- cache generation.
- full-model export.
- official-format `StereoPilot/sample.py` inference.

You can start from the reference file:

```bash
conda env create -f envs/stereopilot_train_5090.yml
conda activate StereoPilot
```

If the source-built CUDA extensions fail during `conda env create`, use the more reliable staged install:

```bash
conda create -n StereoPilot python=3.12.13 -y
conda activate StereoPilot

python -m pip install -U pip wheel ninja packaging
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  torch==2.11.0+cu128 torchvision==0.26.0+cu128 triton==3.6.0

python -m pip install \
  accelerate==1.5.2 \
  av==17.0.1 \
  bitsandbytes==0.49.2 \
  deepspeed==0.18.4 \
  diffusers==0.38.0 \
  einops==0.8.2 \
  huggingface_hub==0.36.2 \
  imageio==2.37.0 \
  imageio-ffmpeg==0.6.0 \
  numpy==1.26.4 \
  opencv-python==4.11.0.86 \
  peft==0.19.1 \
  pillow==11.1.0 \
  safetensors==0.8.0rc0 \
  sentencepiece==0.2.1 \
  tokenizers==0.21.1 \
  toml==0.10.2 \
  torch-optimi==0.3.3 \
  transformers==4.50.0 \
  wandb==0.26.1 \
  pytorch-optimizer==3.10.0 \
  datasets loguru omegaconf iopath termcolor hydra-core easydict ftfy optimum-quanto scipy tensorboard tqdm protobuf

export TORCH_CUDA_ARCH_LIST=12.0
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Verify:

```bash
python - <<'PY'
import torch, flash_attn, deepspeed, transformers, diffusers
print("torch", torch.__version__, torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
print("flash_attn", flash_attn.__version__)
print("deepspeed", deepspeed.__version__)
print("transformers", transformers.__version__)
print("diffusers", diffusers.__version__)
PY
```

## 2. Create the `StereoPilot_accel` environment

This environment is for inference acceleration only. It should start from the working `StereoPilot` environment, then add SageAttention:

```bash
conda create -n StereoPilot_accel --clone StereoPilot -y
conda activate StereoPilot_accel

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=12.0
python -m pip install -U pip wheel ninja packaging
python -m pip install "setuptools<82"
```

Recommended project script:

```bash
bash inference_accel/tools/install_sageattention_accel_env.sh
```

The script clones `StereoPilot` into `StereoPilot_accel` if needed, builds SageAttention from source, and runs a CUDA smoke test.

Reference package pins are also recorded in:

```text
envs/stereopilot_accel_5090.yml
```

Verify:

```bash
conda activate StereoPilot_accel
python - <<'PY'
import torch, sageattention, flash_attn
from sageattention import sageattn
print("torch", torch.__version__, torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
print("flash_attn", flash_attn.__version__)
print("sageattention", getattr(sageattention, "__version__", "unknown"))
q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
torch.cuda.synchronize()
print(out.shape, out.dtype)
PY
```

## 3. Optional `share4video` captioning environment

The default released datasets are already after-caption / before-cache, so this environment is not needed to reproduce the public balanced 5k+5k training recipe.

Use it only if you add new videos and want to regenerate captions with ShareCaptioner-Video.

External sources for this optional workflow:

| Asset | Source |
|---|---|
| ShareGPT4Video official code | https://github.com/ShareGPT4Omni/ShareGPT4Video |
| ShareCaptioner-Video model | https://huggingface.co/Lin-Chen/ShareCaptioner-Video |
| Paper | https://arxiv.org/abs/2406.04325 |

These assets are not included in this repository and are not needed when using the released after-caption datasets.

The working optional environment used on the RTX 5090 machine was:

```text
Python 3.10.20
torch 2.10.0+cu128
torchvision 0.25.0+cu128
transformers 4.37.2
tokenizers 0.15.1
decord 0.6.0
lmdeploy 0.5.3
```

Reference file:

```text
envs/share4video_caption_optional_5090.yml
```

Normal users can skip this if they use the Google Drive processed dataset release described in `docs/model_and_data_downloads.md`.

## 4. Which environment to use for each command

| Task | Environment |
|---|---|
| Download / extract model and data files | base shell is fine |
| Create 5k+5k subset manifests | `StereoPilot` |
| Generate latent/text cache | `StereoPilot` |
| Train FullFT replicate | `StereoPilot` |
| Export full model checkpoint | `StereoPilot` |
| Run official `StereoPilot/sample.py` without acceleration | `StereoPilot` |
| Run SageAttention / BF16 VAE / compile benchmarks | `StereoPilot_accel` |
| Run multi-sample inference acceleration evaluation | `StereoPilot_accel` |
| Generate new ShareCaptioner captions | optional `share4video` |

## 5. Minimal end-to-end sanity checks

After installing environments and placing weights/data, run:

```bash
conda activate StereoPilot
python -m py_compile \
  diffusion-pipe-stereo/train.py \
  diffusion-pipe-stereo/models/wan_stereo.py \
  diffusion-pipe-stereo/tools/create_wan_stereo_subset_manifest.py \
  diffusion-pipe-stereo/tools/export_wan_stereo_full_model.py

conda activate StereoPilot_accel
python -m py_compile \
  inference_accel/tools/benchmark_inference_vae_dtype.py \
  inference_accel/tools/run_vae_accel_multisample_eval.py \
  inference_accel/tools/compare_video_outputs.py
```

Then follow:

```text
docs/model_and_data_downloads.md
docs/training_replicate_runbook.md
docs/inference_acceleration_runbook.md
```
