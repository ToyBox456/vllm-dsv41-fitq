#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch or hardlink the two unchanged official DeepSeek-V4.1-Flash-1214 Engram shards
# (~190 GiB total) into a local hybrid checkpoint directory.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  fetch_engram.sh <TARGET_MODEL_DIR> [--from-local <OFFICIAL_1214_DIR>] [--verify]

Options:
  --from-local DIR   Hardlink (or symlink if cross-device) the two Engram shards from an
                     existing local checkout of deepseek-ai/DeepSeek-V4.1-Flash-1214.
  --verify           Verify SHA-256 checksums of both Engram shards (~190 GiB read).
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

TARGET_DIR="$1"
shift
LOCAL_SRC=""
DO_VERIFY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-local) LOCAL_SRC="$2"; shift 2 ;;
    --verify) DO_VERIFY=1; shift ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

SHARD_1="model-00047-of-00048.safetensors"
SHARD_2="model-00048-of-00048.safetensors"
SHA_1="d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf"
SHA_2="56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead"

mkdir -p "$TARGET_DIR"

if [[ -n "$LOCAL_SRC" ]]; then
  for s in "$SHARD_1" "$SHARD_2"; do
    src="$LOCAL_SRC/$s"
    dst="$TARGET_DIR/$s"
    if [[ ! -f "$src" ]]; then
      echo "ERROR: $src not found" >&2
      exit 1
    fi
    rm -f "$dst"
    ln "$src" "$dst" 2>/dev/null || ln -s "$(realpath "$src")" "$dst"
    echo "Linked $dst -> $src"
  done
else
  if command -v hf >/dev/null 2>&1; then
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
      "$SHARD_1" "$SHARD_2" \
      --local-dir "$TARGET_DIR"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
      "$SHARD_1" "$SHARD_2" \
      --local-dir "$TARGET_DIR"
  else
    echo "ERROR: install huggingface_hub ('pip install -U huggingface_hub') to download Engram shards." >&2
    exit 1
  fi
fi

if [[ "$DO_VERIFY" -eq 1 ]]; then
  echo "Verifying SHA-256 checksums..."
  (cd "$TARGET_DIR" && printf "%s  %s\n%s  %s\n" "$SHA_1" "$SHARD_1" "$SHA_2" "$SHARD_2" | sha256sum -c -)
fi

echo "Engram shards ready in $TARGET_DIR"
