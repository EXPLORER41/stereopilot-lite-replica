# Inference Acceleration Overlay

This folder contains public-safe tools for benchmarking StereoPilot inference acceleration. It expects a sibling `StereoPilot/` directory containing the inference code and checkpoints.

Main path:

```text
SageAttention + BF16 VAE + channels_last_3d + torch.compile(encoder_decoder)
```

Use `STEREOPILOT_ROOT` to point the tools at another StereoPilot checkout and `STEREOPILOT_DATA_ROOT` to point multi-sample evaluation at prepared datasets.
