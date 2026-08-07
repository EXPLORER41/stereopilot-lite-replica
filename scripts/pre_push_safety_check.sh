#!/usr/bin/env bash
set -euo pipefail

mode="index"
case "${1:-}" in
  "") ;;
  --candidate) mode="candidate" ;;
  *)
    echo "usage: $0 [--candidate]" >&2
    exit 2
    ;;
esac

fail=0
scan_files=$(mktemp)
text_scan_files=$(mktemp)
pattern_file=$(mktemp)
windows_pattern_file=$(mktemp)
sensitive_matches=$(mktemp)
windows_matches=$(mktemp)
filtered_matches=$(mktemp)
trap 'rm -f "$scan_files" "$text_scan_files" "$pattern_file" "$windows_pattern_file" "$sensitive_matches" "$windows_matches" "$filtered_matches"' EXIT

if [ "$mode" = "index" ]; then
  # The default release check reads the Git index, not unstaged working-tree
  # content.  In particular, the text scan below uses git grep --cached.
  git ls-files -z > "$scan_files"
else
  # Candidate mode is for pre-staging review.  Include tracked and untracked
  # nonignored files, but omit tracked paths deleted from the working tree.
  while IFS= read -r -d '' path; do
    if [ -e "$path" ] || [ -L "$path" ]; then
      printf '%s\0' "$path"
    fi
  done < <(git ls-files -co --exclude-standard -z) > "$scan_files"
fi

echo "[safety] mode=$mode"
echo "[safety] checking forbidden paths/extensions"
if tr '\0' '\n' < "$scan_files" \
  | grep -E '(^|/)(caption_runs|cache|\.cache)/|(^|/)(global_step[0-9]+|checkpoint[^/]*)/|\.(safetensors|pt|pth|ckpt|bin|onnx|engine|npz|npy|tar|zip|7z|rar|gz|xz|mp4|mkv|mov|avi|webm)$' \
  | grep -v -E '^StereoPilot/sample/[^/]+\.mp4$'; then
  echo "[safety] forbidden artifact found"
  fail=1
fi

echo "[safety] checking workspace artifact directories contain placeholders only"
if tr '\0' '\n' < "$scan_files" \
  | grep -E '^(data|datasets|runs|stereopilot_exports|models)/' \
  | grep -Ev '(^|/)(README\.md|\.gitkeep)$'; then
  echo "[safety] non-placeholder artifact file found"
  fail=1
fi

echo "[safety] checking large files"
if [ "$mode" = "index" ]; then
  # Inspect staged blob sizes, even when an unstaged working-tree version has
  # a different size. Query every object in one cat-file process so this stays
  # fast even in a large repository.
  mapfile -d '' -t index_entries < <(git ls-files -s -z)
  mapfile -t index_sizes < <(
    for entry in "${index_entries[@]}"; do
      metadata=${entry%%$'\t'*}
      object=${metadata#* }
      printf '%s\n' "${object%% *}"
    done | git cat-file --batch-check='%(objectsize)'
  )
  large_files=""
  for index in "${!index_entries[@]}"; do
    if [ "${index_sizes[$index]}" -gt $((95 * 1024 * 1024)) ]; then
      path=${index_entries[$index]#*$'\t'}
      large_files+="${path}"$'\n'
    fi
  done
  large_files=${large_files%$'\n'}
else
  large_files=$(
    LC_ALL=C wc -c --files0-from="$scan_files" \
      | LC_ALL=C awk -v limit=$((95 * 1024 * 1024)) \
          '$1 > limit && $2 != "total" { $1=""; sub(/^ /, ""); print }'
  )
fi
if [ -n "$large_files" ]; then
  printf '%s\n' "$large_files"
  echo "[safety] file larger than 95M found"
  fail=1
fi

echo "[safety] checking sensitive/local path strings"
{
  printf '%s\n' '/home/'"baoyuhao"
  printf '%s\n' '100[.]111[.]'"220[.]101"
  printf '%s\n' 'E:[/\\]BaiduNetdiskDownload([/\\]|$)'
  printf '%s\n' 'baoyu'"hao@"
} > "$pattern_file"
printf '%s\n' 'C:[/\\]Users([/\\]|$)' > "$windows_pattern_file"

if [ "$mode" = "index" ]; then
  git grep --cached -I -n -E -f "$pattern_file" -- . \
    ':!scripts/pre_push_safety_check.sh' > "$sensitive_matches" || true
  git grep --cached -I -n -E -f "$windows_pattern_file" -- . \
    ':!scripts/pre_push_safety_check.sh' > "$windows_matches" || true
else
  while IFS= read -r -d '' path; do
    if [ "$path" != "scripts/pre_push_safety_check.sh" ]; then
      printf '%s\0' "$path"
    fi
  done < "$scan_files" > "$text_scan_files"
  xargs -0 -r grep -I -n -E -f "$pattern_file" -- \
    < "$text_scan_files" > "$sensitive_matches" || true
  xargs -0 -r grep -I -n -E -f "$windows_pattern_file" -- \
    < "$text_scan_files" > "$windows_matches" || true
fi

# Vendored ComfyUI contains literal documentation/test placeholders using
# C:/Users/username and C:/Users/TestUser. Suppress only those generic values
# in the two known vendored files; every other Windows user path still fails.
grep -Ev \
  '^(diffusion-pipe-stereo/submodules/ComfyUI/nodes[.]py:[0-9]+:.*C:/Users/username/|diffusion-pipe-stereo/submodules/ComfyUI/tests-unit/utils/extra_config_test[.]py:[0-9]+:.*C:/Users/TestUser/)' \
  "$windows_matches" > "$filtered_matches" || true
if [ -s "$sensitive_matches" ] || [ -s "$filtered_matches" ]; then
  cat "$sensitive_matches"
  cat "$filtered_matches"
  echo "[safety] sensitive/local path string found"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "[safety] FAILED"
  exit 1
fi

echo "[safety] OK"
