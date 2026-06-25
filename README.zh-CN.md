# StereoPilot-lite Replica：FullFT 训练复刻 + 推理加速

这个分支是 `FullFT-InferAccel`，用于公开整理当前最新的 StereoPilot-lite 研究框架。它包含两条主线：

1. **Training replicate**：复刻并扩展 StereoPilot 的 full-parameter 训练链路。
2. **Inference acceleration**：在官方 StereoPilot 推理框架上探索推理加速，重点包括 SageAttention 和 Wan VAE 加速。

本仓库只上传代码、配置模板、runbook 和目录占位说明；不上传模型权重、训练数据、cache、checkpoint、导出模型或生成视频。

## 目录说明

| 目录 | 作用 |
|---|---|
| `StereoPilot/` | 官方 StereoPilot 推理端 skeleton，包含 `sample.py`、`models/`、`toml/`、`utils/` 和官方 sample。真实 checkpoint 需要用户自己下载后放入 `StereoPilot/ckpt/`。 |
| `diffusion-pipe-stereo/` | 最新 full-parameter training replicate 主体。包含 Wan/StereoPilot 训练代码、`cycle_recon` loss、ShareCaptioner caption 工具、fixed-seed subset manifest、QA、cache、export 等工具。 |
| `inference_accel/` | 推理加速 overlay。包含 SageAttention backend patch、BF16 VAE、`channels_last_3d`、VAE encoder/decoder `torch.compile` benchmark，以及多样本质量评估脚本。 |
| `docs/` | 项目文档和 runbook，包括训练复刻、推理加速、数据格式、权重放置位置等说明。 |
| `data/` | prepared training data 的占位目录。真实 left/right mp4、caption txt、cache 不上传。 |
| `datasets/` | raw 或外部下载数据集的占位目录。真实原始数据不上传。 |
| `models/` | 外部模型权重占位说明。真实权重不上传。 |
| `runs/` | 训练输出占位目录。真实 checkpoint、log、DeepSpeed state 不上传。 |
| `stereopilot_exports/` | official-format safetensors 和 inference output 的占位目录。真实导出权重和视频不上传。 |
| `scripts/` | 仓库安全检查和结构检查脚本，用于避免误传数据、权重、cache、真实路径。 |

## 需要用户自行准备的外部文件

本仓库不上传模型权重。请从官方来源自行下载 checkpoint，并放到 `StereoPilot/ckpt/` 下。

| 文件 | 官方来源 | 本地放置路径 |
|---|---|---|
| StereoPilot 官方权重 | [KlingTeam/StereoPilot](https://huggingface.co/KlingTeam/StereoPilot) | `StereoPilot/ckpt/StereoPilot.safetensors` |
| Wan2.1 base model | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | `StereoPilot/ckpt/Wan2.1-T2V-1.3B/` |

推荐下载命令：

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download KlingTeam/StereoPilot StereoPilot.safetensors --local-dir StereoPilot/ckpt
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir StereoPilot/ckpt/Wan2.1-T2V-1.3B
```

下载后的 checkpoint 不要提交进 Git。

训练数据需要整理为：

```text
data/<dataset_name>/
  left/
    clip_000001.mp4
  right/
    clip_000001.mp4
    clip_000001.txt
    cache/wan_stereo/cache_512x288x81/
```

## 已处理数据包下载

为了便于组内复现，目前已将 after-caption / before-cache 阶段的数据包上传到百度网盘：

```text
链接：https://pan.baidu.com/s/17Rx4y81n4OfNn36Uw7CvFA
提取码：7138
```

网盘文件夹中包含两个数据包和对应的 SHA256 校验文件：

| 压缩包 | 内容 | 解压到哪里 | 解压后的本地路径 |
|---|---|---|---|
| `stereo4d_hf_all_usable_832x480_sharecaptioner_after_caption_before_cache.tar.zst` | Stereo4D-derived parallel 数据，6241 对带 caption 的左右目视频 | 仓库的 `data/` 目录 | `data/stereo4d_hf_all_usable_832x480_sharecaptioner/` |
| `3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst` | 3D Movie converged 数据，6858 对带 caption 的左右目视频 | 仓库的 `data/` 目录 | `data/3dmovie_all_832x480_sharecaptioner_84f/` |

推荐解压流程：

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

这两个包都**不包含 cache**。训练前需要根据目标 bucket 在本地重新生成 cache，例如 balanced 512 训练使用 `cache_512x288x81`。

### Stereo4D HF pre-rectified 数据源

本复刻目前使用第三方 Hugging Face 上已经预处理好的 Stereo4D left/right perspective clips 作为 parallel-domain Stereo4D 数据源：

| 视角 | Hugging Face 数据集 | 本地放置路径 |
|---|---|---|
| 左目 | [KevinMathew/stereo4d-lefteye-perspective](https://huggingface.co/datasets/KevinMathew/stereo4d-lefteye-perspective) | `data/stereo4d_hf_all_usable_832x480/left/` |
| 右目 | [KevinMathew/stereo4d-righteye-perspective](https://huggingface.co/datasets/KevinMathew/stereo4d-righteye-perspective) | `data/stereo4d_hf_all_usable_832x480/right/` |

放好视频后，运行 ShareCaptioner 流程生成带 caption 的训练目录：

```text
data/stereo4d_hf_all_usable_832x480_sharecaptioner/
  left/*.mp4
  right/*.mp4
  right/*.txt
```

其中：

- Stereo4D-derived 数据使用 `domain_label = 'parallel'`。
- 3D Movie 数据使用 `domain_label = 'converged'`。
- caption 放在 `right/*.txt`，与同名 right-eye video 对应。
- cache 可以按 batch 单独生成，训练时通过多个 `[[directory]]` 混合读取。

## Training replicate 主线

当前训练复刻框架支持：

- full-parameter training，不是 LoRA；
- ShareCaptioner-based video captions；
- Stereo4D parallel + 3D Movie converged mixed-domain training；
- `cycle_recon` loss；
- `cycle_loss_weight = 0.5`；
- `cycle_detach = false`；
- fixed-seed `sample_manifest`，用于可复现地抽取 balanced subset；
- balanced 5k Stereo4D + 5k 3D Movie；
- `gradient_accumulation_steps = 16`，等效 batch size 16；
- 10 epochs，每 2 epochs 保存 checkpoint；
- 导出官方 StereoPilot 格式 safetensors。

推荐入口文档：

```text
docs/training_replicate_runbook.md
docs/data_layout.md
docs/model_and_data_downloads.md
```

核心配置模板：

```text
diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml
diffusion-pipe-stereo/examples/wan_stereo_fullft_balanced5k_512_ga16_10epoch.toml
```

## Inference acceleration 主线

当前推理加速框架的主要路线是：

```text
SageAttention + BF16 VAE + channels_last_3d + torch.compile(encoder_decoder)
```

它用于对比：

- 原始 native StereoPilot inference；
- SageAttention-only；
- BF16 VAE；
- BF16 VAE + channels_last_3d；
- BF16 VAE + channels_last_3d + VAE encoder/decoder compile。

推理加速部分提供：

- stage timing：preprocess、VAE encode、text encode、transformer、VAE decode、save video；
- end-to-end latency；
- peak VRAM；
- optimized vs original output 质量护栏；
- 对有 GT 的样本额外计算 output vs GT 指标；
- 多样本 evaluation manifest 和 summary。

推荐入口文档：

```text
docs/inference_acceleration_runbook.md
docs/attention_and_vae_accel_notes.md
```

核心工具：

```text
inference_accel/tools/attention_backend_patch.py
inference_accel/tools/benchmark_inference_vae_dtype.py
inference_accel/tools/run_vae_accel_multisample_eval.py
inference_accel/tools/compare_video_outputs.py
inference_accel/tools/profile_stereopilot_inference.py
inference_accel/tools/profile_wan_vae_internal.py
```

## 本分支没有上传什么

为了保持 GitHub 仓库轻量、可公开、可复现，本分支明确不包含：

```text
*.safetensors
*.pt / *.pth / *.ckpt
*.mp4 / *.mkv 训练视频数据
cache/
runs/
caption_runs/
accel_outputs/
stereopilot_exports/ 中的真实导出权重
raw movie files
prepared datasets
DeepSpeed global_step*
```

如果需要运行实验，请按照文档下载权重、准备数据、生成 caption/cache，然后运行对应 runbook 中的命令。

## 安全检查

提交或推送前建议运行：

```bash
bash scripts/pre_push_safety_check.sh
bash scripts/check_workspace_layout.sh
```

这两个脚本会检查是否误传了权重、视频、cache、runs、真实路径或大文件。
