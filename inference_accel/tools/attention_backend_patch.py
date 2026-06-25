"""Patch Wan flash_attention for inference acceleration experiments.

This module is intentionally conservative:
- ``native`` records timing/shape data while preserving the original Wan path.
- ``sdpa`` is an exact-ish PyTorch fallback for smoke testing the patch path.
- ``sageattention`` is an experimental wrapper and falls back loudly if the
  installed package/API is incompatible.

The patch targets the function references used by Wan2.1:
``wan.modules.attention.flash_attention`` and the copies imported into
``wan.modules.model`` / ``wan.modules.clip``.
"""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F


_ORIGINALS: dict[str, Callable[..., torch.Tensor]] = {}
_RECORDS: list[dict[str, Any]] = []
_CONFIG: dict[str, Any] = {
    "backend": "native",
    "profile": False,
    "max_records": 10000,
    "fallback_to_native": True,
}


def reset_attention_records() -> None:
    """Clear collected attention-call records."""
    _RECORDS.clear()


def get_attention_records() -> list[dict[str, Any]]:
    """Return a shallow copy of collected attention-call records."""
    return list(_RECORDS)


def save_attention_records(path: str | Path) -> None:
    """Write collected attention-call records as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_RECORDS, indent=2), encoding="utf-8")


def _shape(x: Any) -> list[int] | None:
    return list(x.shape) if hasattr(x, "shape") else None


def _tensor_len_list(x: Any) -> list[int] | None:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return [int(v) for v in x.detach().cpu().view(-1).tolist()]
    try:
        return [int(v) for v in x]
    except TypeError:
        return None


def _dense_attention_elements(q: torch.Tensor, k: torch.Tensor) -> int:
    # q/k layout: [B, L, H, D]
    return int(q.shape[0] * q.shape[2] * q.shape[1] * k.shape[1])


def _call_with_optional_cuda_timing(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, float | None]:
    if not _CONFIG["profile"] or not torch.cuda.is_available():
        start = time.perf_counter()
        out = fn()
        if _CONFIG["profile"]:
            return out, (time.perf_counter() - start) * 1000.0
        return out, None

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_event.record()
    out = fn()
    end_event.record()
    torch.cuda.synchronize()
    return out, float(start_event.elapsed_time(end_event))


def _can_use_dense_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    q_lens: Any,
    k_lens: Any,
    window_size: tuple[int, int],
    causal: bool,
) -> bool:
    """Check whether SDPA/Sage dense wrappers can preserve this call."""
    if window_size != (-1, -1):
        return False
    if causal:
        return False

    q_lengths = _tensor_len_list(q_lens)
    k_lengths = _tensor_len_list(k_lens)
    if q_lengths is not None and any(v != int(q.shape[1]) for v in q_lengths):
        return False
    if k_lengths is not None and any(v != int(k.shape[1]) for v in k_lengths):
        return False
    return True


def _sdpa_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_lens=None,
    k_lens=None,
    dropout_p: float = 0.0,
    softmax_scale=None,
    q_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    dtype=torch.bfloat16,
    **_: Any,
) -> torch.Tensor:
    if not _can_use_dense_backend(q, k, q_lens, k_lens, window_size, causal):
        raise RuntimeError("SDPA backend only supports dense non-causal full-length attention calls.")
    out_dtype = q.dtype
    if q_scale is not None:
        q = q * q_scale
    qh = q.transpose(1, 2).to(dtype)
    kh = k.transpose(1, 2).to(dtype)
    vh = v.transpose(1, 2).to(dtype)
    out = F.scaled_dot_product_attention(
        qh,
        kh,
        vh,
        dropout_p=dropout_p,
        is_causal=False,
        scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous().to(out_dtype)


def _sage_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_lens=None,
    k_lens=None,
    dropout_p: float = 0.0,
    softmax_scale=None,
    q_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    dtype=torch.bfloat16,
    **_: Any,
) -> torch.Tensor:
    if dropout_p != 0:
        raise RuntimeError("SageAttention wrapper only supports dropout_p=0 for inference.")
    if softmax_scale is not None:
        raise RuntimeError("SageAttention wrapper currently expects default softmax scale.")
    if q_scale is not None:
        q = q * q_scale
    if not _can_use_dense_backend(q, k, q_lens, k_lens, window_size, causal):
        raise RuntimeError("SageAttention wrapper only supports dense non-causal full-length calls.")

    try:
        from sageattention import sageattn
    except Exception as exc:  # pragma: no cover - depends on remote package
        raise RuntimeError(f"sageattention import failed: {exc}") from exc

    out_dtype = q.dtype
    # Wan layout is [B, N, H, D]. SageAttention commonly accepts [B, H, N, D]
    # with tensor_layout="HND". If the installed API differs, this raises and
    # the caller may fall back to native.
    qh = q.transpose(1, 2).contiguous().to(dtype)
    kh = k.transpose(1, 2).contiguous().to(dtype)
    vh = v.transpose(1, 2).contiguous().to(dtype)
    try:
        out = sageattn(qh, kh, vh, tensor_layout="HND", is_causal=False)
    except TypeError:
        out = sageattn(qh, kh, vh)
    return out.transpose(1, 2).contiguous().to(out_dtype)


def _dispatch_backend(original: Callable[..., torch.Tensor], backend: str, kwargs: dict[str, Any]) -> torch.Tensor:
    if backend == "native":
        return original(**kwargs)
    if backend == "sdpa":
        return _sdpa_flash_attention(**kwargs)
    if backend == "sageattention":
        return _sage_flash_attention(**kwargs)
    raise ValueError(f"Unknown attention backend: {backend}")


def _make_patched_flash_attention(original: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    def patched_flash_attention(
        q,
        k,
        v,
        q_lens=None,
        k_lens=None,
        dropout_p=0.0,
        softmax_scale=None,
        q_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
        dtype=torch.bfloat16,
        version=None,
    ):
        backend = str(_CONFIG["backend"])
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            dtype=dtype,
            version=version,
        )
        record: dict[str, Any] | None = None
        if _CONFIG["profile"] and len(_RECORDS) < int(_CONFIG["max_records"]):
            record = {
                "index": len(_RECORDS),
                "backend_requested": backend,
                "q_shape": _shape(q),
                "k_shape": _shape(k),
                "v_shape": _shape(v),
                "q_lens": _tensor_len_list(q_lens),
                "k_lens": _tensor_len_list(k_lens),
                "window_size": list(window_size) if isinstance(window_size, tuple) else window_size,
                "causal": bool(causal),
                "dense_attention_elements": _dense_attention_elements(q, k),
                "fallback": False,
                "error": None,
            }

        def run() -> torch.Tensor:
            nonlocal backend
            try:
                return _dispatch_backend(original, backend, kwargs)
            except Exception as exc:
                if backend == "native" or not _CONFIG["fallback_to_native"]:
                    raise
                if record is not None:
                    record["fallback"] = True
                    record["error"] = str(exc)
                backend = "native"
                return original(**kwargs)

        out, elapsed_ms = _call_with_optional_cuda_timing(run)
        if record is not None:
            record["backend_used"] = backend
            record["elapsed_ms"] = elapsed_ms
            record["out_shape"] = _shape(out)
            _RECORDS.append(record)
        return out

    patched_flash_attention._stereopilot_accel_patch = True  # type: ignore[attr-defined]
    return patched_flash_attention


def install_attention_backend(
    backend: str = "native",
    *,
    profile: bool = False,
    max_records: int = 10000,
    fallback_to_native: bool = True,
) -> None:
    """Install an attention backend patch into Wan modules."""
    _CONFIG.update(
        backend=backend,
        profile=profile,
        max_records=max_records,
        fallback_to_native=fallback_to_native,
    )

    modules = []
    for module_name in ("wan.modules.attention", "wan.modules.model", "wan.modules.clip"):
        try:
            modules.append(importlib.import_module(module_name))
        except Exception:
            continue

    attention_module = importlib.import_module("wan.modules.attention")
    original = _ORIGINALS.get("wan.modules.attention.flash_attention")
    if original is None:
        current = getattr(attention_module, "flash_attention")
        original = getattr(current, "_stereopilot_original", current)
        _ORIGINALS["wan.modules.attention.flash_attention"] = original

    patched = _make_patched_flash_attention(original)
    patched._stereopilot_original = original  # type: ignore[attr-defined]
    for module in modules:
        if hasattr(module, "flash_attention"):
            setattr(module, "flash_attention", patched)


def uninstall_attention_backend() -> None:
    """Restore the original Wan flash_attention function if it was patched."""
    original = _ORIGINALS.get("wan.modules.attention.flash_attention")
    if original is None:
        return
    for module_name in ("wan.modules.attention", "wan.modules.model", "wan.modules.clip"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if hasattr(module, "flash_attention"):
            setattr(module, "flash_attention", original)
