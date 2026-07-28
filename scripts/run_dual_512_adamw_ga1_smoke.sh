#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 RESOLVED_CONFIG EVIDENCE_DIR [extra train.py arguments...]" >&2
  exit 2
fi

config_path=$1
evidence_dir=$2
shift 2

if [ ! -f "$config_path" ]; then
  echo "config does not exist: $config_path" >&2
  exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd "$script_dir/.." && pwd)
train_dir="$workspace/diffusion-pipe-stereo"
mkdir -p "$evidence_dir"
evidence_dir=$(cd "$evidence_dir" && pwd)
config_path=$(cd "$(dirname "$config_path")" && pwd)/$(basename "$config_path")

# This must be set before Python initializes CUDA. It was part of the validated
# RTX 5090 smoke environment.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}

cd "$train_dir"
python tools/run_with_vram_monitor.py \
  --csv "$evidence_dir/gpu_monitor.csv" \
  --summary-json "$evidence_dir/gpu_monitor_summary.json" \
  --gpu-index "${GPU_INDEX:-0}" \
  -- \
  deepspeed --num_gpus=1 train.py --deepspeed \
    --config "$config_path" --trust_cache "$@" \
  2>&1 | tee "$evidence_dir/train.log"
