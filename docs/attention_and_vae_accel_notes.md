# Attention And VAE Acceleration Notes

Attention profiling was used to inspect self-attention locality without changing the original inference output. Early fixed-window local candidates did not remain safe under stricter profiling and quality validation, so fixed local sparse attention is treated as negative evidence rather than the main path.

SageAttention is a practical dense attention acceleration baseline: it speeds up the transformer part, but total latency remains dominated by Wan VAE encode/decode. The current practical path therefore prioritizes VAE acceleration: BF16 VAE, `channels_last_3d`, and `torch.compile` for encoder/decoder, optionally combined with SageAttention.
