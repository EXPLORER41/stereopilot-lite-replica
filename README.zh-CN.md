# StereoPilot-lite Replica：Dual FullFT 训练复刻 + 推理加速

> **版本状态：** 当前代码树对应 **FullFT-InferAccel-v4** 分支。512 cache 下的 dual + 标准
> AdamW + GA1 冷启动、step 2 到 step 3 恢复，以及官方 L2R 推理 smoke 已在
> 单张 RTX 5090 32 GiB 上通过。


`FullFT-InferAccel-v4` 用于公开整理 StereoPilot-lite 研究框架。它新增独立 L2R/R2L dual-backbone FullFT 链路，保留 v3 shared-backbone 基线，并继续保留推理加速工具。

1. **Training replicate**：复刻并扩展 StereoPilot 的 full-parameter 训练链路。
2. **Inference acceleration**：在官方 StereoPilot 推理框架上探索推理加速，重点包括 SageAttention 和 Wan VAE 加速。

## v4 相比 v3 的变化

| 方面 | v3 | v4 |
|---|---|---|
| 训练拓扑 | `wan_stereo`：两个方向共用一套 Transformer | 新增 `wan_stereo_dual`：L2R/R2L 使用独立 Transformer，更接近论文公开描述中的双生成器拓扑；v3 链路继续保留 |
| Cache 身份 | 模型身份和 VAE/text cache 身份都使用 `wan_stereo` | dual 在运行和 checkpoint 中保留 `name = 'wan_stereo_dual'`，同时通过 `cache_namespace = 'wan_stereo'` 复用兼容 cache |
| 保存与验证 | shared-backbone 导出链路 | 新增独立 L2R/R2L 导出、`dual_backbone_manifest.json`、固定 experiment/rank 初始 seed、artifact validator、契约测试和显存监控 |
| 推理加速 | SageAttention 和 Wan VAE 加速工具 | 与 v3 相同；v4 继续复用原有加速 overlay 和官方推理 skeleton |

v4 是在公开信息基础上的工程复刻，拓扑比 v3 更接近论文描述，但不声称完整复现未公开的官方训练系统。

## 选择并解析 dual 配置

| 使用目的 | 训练配置 | Dataset 配置 | 验证状态 |
|---|---|---|---|
| RTX 5090 工程 smoke：512、标准 AdamW、GA1 | [`wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml`](diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml) | [`wan_stereo_dataset.balanced5k_512_ga16.toml`](diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_512_ga16.toml) | 已通过冷启动两个 update、step 2 到 step 3 恢复及官方 L2R 推理；只证明工程链路，不证明收敛或质量 |
| 高显存目标：832、标准 AdamW、GA16 | [`wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml`](diffusion-pipe-stereo/examples/wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml) | [`wan_stereo_dataset.balanced5k_832_ga16.toml`](diffusion-pipe-stereo/examples/wan_stereo_dataset.balanced5k_832_ga16.toml) | 已通过结构和配置契约检查，可作为高显存环境的验证起点；硬件可行性和长跑稳定性尚未验证 |
| v3 shared-backbone 基线 | 现有 `wan_stereo_*` examples | 对应的 512 或 832 dataset 模板 | 继续保留，用于 shared 与 dual 的受控对比 |

已知 512/GA16 dual + 标准 AdamW 超出 32 GiB RTX 5090：update 1 完成，但 update 2 的第二个 microbatch backward OOM。

### 在哪里修改配置

先把选定的训练 TOML 和 dataset TOML 复制到 Git checkout 外的机器本地目录，只在该副本中解析机器路径；不要提交 resolved 配置。Runbook 将这个外部目录记为 `$LOCAL_ROOT/configs`。把配置和原始 telemetry 放在 checkout 外，可以避免 `git add` 意外收集机器路径或凭据。

- 训练 TOML：设置 `output_dir`、`dataset`（指向 resolved dataset TOML，
  不是数据目录）和 `[model].ckpt_path`。
- Dataset TOML：核对 `size_buckets`；每个 `[[directory]].path` 指向
  right-eye 目录，`control_path` 指向对应 left-eye 目录，
  `sample_manifest` 指向目标 manifest。
- 两个 balanced-5k manifest 不随仓库上传；cache 前应按 dual runbook 中的
  固定 seed 和 domain label 生成。
- GA 只由训练 TOML 中的 `gradient_accumulation_steps` 控制。Dataset
  历史文件名里的 `_ga16` 不控制 GA，也不会改变 cache 内容。
- 保持 dual 的硬约束：`model.type = 'wan_stereo_dual'`、
  `pipeline_stages = 1`、`model.cache_text_embeddings = true`、
  `model.stereo_loss_mode = 'cycle_recon'`、`blocks_to_swap = 0`，并且不要
  添加 adapter/LoRA 配置。

不要只把 GA1 smoke 文件中的 GA1 改成 GA16 后用于长跑。该文件还包含
`max_steps = 2`、`warmup_steps = 0` 和按 step 保存，只用于两-update 工程
验证。正式长跑应从公开的 832/GA16 高显存目标模板开始。

### 高显存环境中的 832/GA16

仓库提供 832/GA16 模板，供具备合适高显存算力的用户验证目标配置；它不是已经完成端到端验证的 recipe。长跑前应先准备匹配的 832 cache，并派生一个使用独立输出目录的两-update preflight 配置。只有当视频、caption、manifest、bucket/帧数和基础 VAE/text encoder 全部匹配时，才能使用 `--trust_cache`。

`pipeline_stages = 1` 是硬约束，不会把两套 Transformer 自动拆到不同
GPU。每个 data-parallel rank 都必须有足够显存容纳完整 dual 参数、梯度、
activations、运行 buffers 和未分片的标准 AdamW state。数据并行下的有效
global batch 为：

```text
micro_batch_size_per_gpu x gradient_accumulation_steps x data_parallel_world_size
```

因此 MB1 + GA16 在 `N` 个 data-parallel rank 上的 global batch 是 `16N`，
不是 16。使用单个 data-parallel rank 最能保持公开 GA16 配置的实验语义；
把 GA 改为 `16/N`（结果为整数时）虽然可以维持 global batch 16，但这已经
是需要单独标注的实验，不再是公开的 GA16 配置。目前不声明 832/GA16 的
最低显存要求，应先运行短程 preflight。路径解析、cache 生成、
preflight 校验和长跑切换见
[`832/GA16 高显存 quick start`](docs/dual_backbone_training_runbook.md#7-high-memory-832ga16-quick-start)。

本仓库只上传代码、配置模板、runbook 和目录占位说明；不上传模型权重、训练数据、cache、checkpoint、导出模型或生成视频。

## 目录说明

| 目录 | 作用 |
|---|---|
| `StereoPilot/` | 官方 StereoPilot 推理端 skeleton，包含 `sample.py`、`models/`、`toml/`、`utils/` 和官方 sample。真实 checkpoint 需要用户自己下载后放入 `StereoPilot/ckpt/`。 |
| `diffusion-pipe-stereo/` | 最新 full-parameter training replicate 主体。包含 Wan/StereoPilot 训练代码、`cycle_recon` loss、ShareCaptioner caption 工具、fixed-seed subset manifest、QA、cache、export 等工具。 |
| `inference_accel/` | 推理加速 overlay。包含 SageAttention backend patch、BF16 VAE、`channels_last_3d`、VAE encoder/decoder `torch.compile` benchmark，以及多样本质量评估脚本。 |
| `docs/` | 项目文档和 runbook，包括安装、训练复刻、推理加速、数据格式、权重放置位置等说明。 |
| `envs/` | 面向 RTX 5090 / CUDA 12.8 的 Conda 环境参考文件。 |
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


训练数据需要整理为：

```text
data/<dataset_name>/
  left/
    clip_000001.mp4
  right/
    clip_000001.mp4
    clip_000001.txt
    cache/wan_stereo/cache_<bucket>/
```

## 已处理数据包下载

为了便于组内复现，目前已将 after-caption / before-cache 阶段的数据包上传到 Google Drive 文件夹：

```text
链接：https://drive.google.com/drive/folders/1bKKTdAPXoXW0pweWmVxcyxafQJ9Bwopb?usp=drive_link
```

当前 3D Movie converged-stereo release 共 **31,251 个已 caption clips**，分为三个不可变的 `.tar.zst` 压缩包：Batch1（6,858）、Batch2（6,242）和 Batch3（18,151）。在网盘共享目录中，先打开 `3dmovie_release_all_31251clips/`，其中包含：

- `release_manifest.json`：压缩包名、SHA256、clip 数量、目录布局和 QA 范围。
- `README.md`：校验、解压、QA、cache 和训练说明。
- `wan_stereo_dataset_3dmovie_all_31251.toml`：与当前 release 布局对应的 7 个数据根目录模板。

请下载三个压缩包及其 `.sha256` 校验文件，完成校验后解压到同一个数据父目录。不要将不同 release 或 batch 的 `left/`、`right/` 目录扁平合并，因为 clip 文件名只在各自数据根目录内唯一。Batch1 和 Batch2 各解压为一个数据根目录；Batch3 在其 release 容器下解压为 Batch13--Batch17 五个数据根目录。

```bash
archive='3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst'
sidecar="${archive}.sha256"
expected=$(awk '{print $1}' "$sidecar")
actual=$(sha256sum "$archive" | awk '{print $1}')
test "$expected" = "$actual" && echo 'SHA256 OK'

mkdir -p /path/to/stereopilot-lite-replica/data/3dmovie
tar -I zstd -xf 3dmovie_all_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data/3dmovie
tar -I zstd -xf 3dmovie_incremental_captain_batch8_12_832x480_sharecaptioner_84f_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data/3dmovie
tar -I zstd -xf 3dmovie_release_batch3_18151clips_batches13_17_sharecaptioner_after_caption_before_cache.tar.zst \
  -C /path/to/stereopilot-lite-replica/data/3dmovie
```

这些压缩包都处于 after-caption / before-cache 阶段，不包含 cache。请使用提供的 7-root TOML，先对每个 root 运行 `diffusion-pipe-stereo/tools/wan_stereo_dataset_qa.py`，再为选定训练 bucket 本地生成 cache。公开复现的 fixed-seed 5k/5k 配方仍是较小的独立配方，不会自动使用扩展后的 31,251-clip release，并且仍需单独提供 Stereo4D parallel 数据根目录；完整下载与训练说明见 `docs/model_and_data_downloads.md`。

### Captioner 来源说明

已经发布的数据包里已经包含 `right/*.txt` captions，所以正常复现训练时不需要重新跑 captioner。如果后续新增视频、想自己重新生成 captions，可以使用本仓库里的 ShareCaptioner 工具，并自行下载以下外部上游资源：

| 资源 | 来源 |
|---|---|
| ShareGPT4Video 官方代码 | https://github.com/ShareGPT4Omni/ShareGPT4Video |
| ShareCaptioner-Video 模型 | https://huggingface.co/Lin-Chen/ShareCaptioner-Video |
| 论文 | https://arxiv.org/abs/2406.04325 |

这些外部代码/模型不随本仓库一起上传。若要自己跑 caption generation，请参考 `diffusion-pipe-stereo/docs/sharecaptioner_captioning.md` 和 `envs/share4video_caption_optional_5090.yml`。

## Training replicate 主线

当前训练复刻框架明确区分两种 FullFT 模型：

- `wan_stereo`：v3 的 shared-backbone 工程基线；
- `wan_stereo_dual`：v4 的独立 L2R/R2L Transformer 链路，更接近论文公开描述中的双生成器拓扑。

两者使用兼容的 `wan_stereo` VAE/text cache namespace，但 dual 在日志、checkpoint 和 manifest 中保留自己的 `wan_stereo_dual` 身份。框架支持：

- full-parameter training，不是 LoRA；
- ShareCaptioner-based video captions；
- Stereo4D parallel + 3D Movie converged mixed-domain training；
- `cycle_recon` loss；
- `cycle_loss_weight = 0.5`；
- `cycle_detach = false`；
- fixed-seed `sample_manifest`，用于可复现地抽取 balanced subset；
- balanced 5k Stereo4D + 5k 3D Movie；
- dual 分别导出 L2R `model.safetensors` 和 R2L `r2l_model.safetensors`；
- dual manifest 和完整 DeepSpeed checkpoint 链路。

配置选择、路径解析和 GA1/GA16 的证据边界已汇总在本 README 开头。5090
脱敏证据和准确结论边界见
[`docs/validation/dual_adamw_ga1_5090.md`](docs/validation/dual_adamw_ga1_5090.md)，
完整 dual 工作流见
[`docs/dual_backbone_training_runbook.md`](docs/dual_backbone_training_runbook.md)。

推荐入口文档：

```text
docs/INSTALL.md
docs/training_replicate_runbook.md
docs/dual_backbone_training_runbook.md
docs/data_layout.md
docs/model_and_data_downloads.md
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
docs/INSTALL.md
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
