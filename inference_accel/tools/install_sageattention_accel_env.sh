#!/usr/bin/env bash
set -eo pipefail

ACCEL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOG="$ACCEL_ROOT/accel_outputs/sageattention_install.log"
mkdir -p "$ACCEL_ROOT/accel_outputs" "$ACCEL_ROOT/third_party"

{
  date
  echo "=== conda env setup ==="
  . /opt/miniconda3/etc/profile.d/conda.sh
  if conda env list | awk '{print $1}' | grep -qx StereoPilot_accel; then
    echo "StereoPilot_accel already exists"
  else
    conda create -n StereoPilot_accel --clone StereoPilot -y
  fi

  conda activate StereoPilot_accel

  echo "=== python/torch ==="
  python3 - <<'PY'
import sys
import torch
print(sys.version)
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
PY

  echo "=== install build helpers ==="
  python -m pip install -U pip wheel ninja packaging
  python -m pip install "setuptools<82"

  echo "=== install SageAttention from source ==="
  python -m pip uninstall -y sageattention || true
  cd "$ACCEL_ROOT/third_party"
  if [ -d SageAttention/.git ]; then
    cd SageAttention
    git fetch --all --tags
    git reset --hard origin/main
  else
    git clone https://github.com/thu-ml/SageAttention.git
    cd SageAttention
  fi

  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="${CUDA_HOME}/bin:${CONDA_PREFIX}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
  export EXT_PARALLEL="${EXT_PARALLEL:-4}"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:---threads 8 --expt-relaxed-constexpr --expt-extended-lambda -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__ -U__CUDA_NO_BFLOAT162_OPERATORS__ -U__CUDA_NO_BFLOAT162_CONVERSIONS__}"
  export MAX_JOBS="${MAX_JOBS:-16}"
  rm -rf build
  python setup.py install

  echo "=== verify sageattention ==="
  cd "$ACCEL_ROOT"
  python3 - <<'PY'
import torch
import sageattention
from sageattention import sageattn
print("sageattention", getattr(sageattention, "__version__", "unknown"))
q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
torch.cuda.synchronize()
out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
torch.cuda.synchronize()
print(out.shape, out.dtype)
PY
  date
} 2>&1 | tee "$LOG"
