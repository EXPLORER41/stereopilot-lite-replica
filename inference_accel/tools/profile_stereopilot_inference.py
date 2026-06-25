"""Convenience wrapper for attention/block profiling.

This script forwards to ``benchmark_inference.py`` while enabling attention
and transformer-block profiling. Use it for Phase 1/2 diagnostics before
trying sparse or FP8 kernels.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ACCEL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("STEREOPILOT_ROOT", REPO_ROOT / "StereoPilot")).resolve()
for import_root in (Path(__file__).resolve().parent, ACCEL_ROOT, PROJECT_ROOT):
    import_root_str = str(import_root)
    if import_root_str not in sys.path:
        sys.path.insert(0, import_root_str)

from tools.benchmark_inference import main  # noqa: E402


if __name__ == "__main__":
    if "--profile-attention" not in sys.argv:
        sys.argv.append("--profile-attention")
    if "--profile-blocks" not in sys.argv:
        sys.argv.append("--profile-blocks")
    if "--profile-sample-stages" not in sys.argv:
        sys.argv.append("--profile-sample-stages")
    main()
