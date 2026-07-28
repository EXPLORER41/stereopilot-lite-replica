#!/usr/bin/env bash
set -euo pipefail

fail=0

echo "[safety] checking forbidden tracked paths/extensions"
if git ls-files | grep -E '(^|/)(caption_runs|cache|\.cache)/|(^|/)(global_step[0-9]+|checkpoint[^/]*)/|\.(safetensors|pt|pth|ckpt|bin|onnx|engine|npz|npy|tar|zip|7z|rar|gz|xz|mp4|mkv|mov|avi|webm)$' | grep -v -E '^StereoPilot/sample/[^/]+\.mp4$'; then
  echo "[safety] forbidden tracked artifact found"
  fail=1
fi

echo "[safety] checking workspace artifact directories contain placeholders only"
if git ls-files data datasets runs stereopilot_exports models | grep -Ev '(^|/)(README\.md|\.gitkeep)$'; then
  echo "[safety] non-placeholder artifact file tracked"
  fail=1
fi

echo "[safety] checking large files"
large_files=$(
  git ls-files -co --exclude-standard -z \
    | LC_ALL=C wc -c --files0-from=- \
    | LC_ALL=C awk -v limit=$((95 * 1024 * 1024)) \
        '$1 > limit && $2 != "total" { $1=""; sub(/^ /, ""); print }'
)
if [ -n "$large_files" ]; then
  printf '%s\n' "$large_files"
  echo "[safety] file larger than 95M found"
  fail=1
fi

echo "[safety] checking sensitive/local path strings"
pattern_file=$(mktemp)
trap 'rm -f "$pattern_file"' EXIT
{
  printf '%s\n' '/home/'"baoyuhao"
  printf '%s\n' '100[.]111[.]'"220[.]101"
  printf '%s\n' 'C:'\\'Users'
  printf '%s\n' 'E:'\\'BaiduNetdiskDownload'
  printf '%s\n' 'baoyu'"hao@"
} > "$pattern_file"
if git grep -I -n -E -f "$pattern_file" -- . ':!scripts/pre_push_safety_check.sh'; then
  echo "[safety] sensitive/local path string found"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "[safety] FAILED"
  exit 1
fi

echo "[safety] OK"
