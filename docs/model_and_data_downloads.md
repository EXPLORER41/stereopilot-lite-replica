# Model And Data Placement

This repository does not include checkpoints or datasets. Download them separately and place them in the expected workspace layout.

```text
StereoPilot/ckpt/Wan2.1-T2V-1.3B/
StereoPilot/ckpt/StereoPilot.safetensors
data/<dataset_name>/left/*.mp4
data/<dataset_name>/right/*.mp4
data/<dataset_name>/right/*.txt
```

After captions are in place, generate caches with the diffusion-pipe training script and keep them under each dataset's `right/cache/wan_stereo/` folder. Do not commit caches or checkpoints to Git.
