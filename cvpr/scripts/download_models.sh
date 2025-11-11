#!/usr/bin/env bash
set -euo pipefail

DEST=${1:-models}
mkdir -p "$DEST"

declare -A URLS
URLS[modnet]="https://github.com/Xuebinqin/MODNet/raw/master/pretrained/modnet_photographic_portrait_matting.onnx"
URLS[rvm]="https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0/rvm_mobilenetv3_fp32.onnx"

for name in "${!URLS[@]}"; do
  url=${URLS[$name]}
  target="$DEST/${name}.onnx"
  if [[ -f "$target" ]]; then
    echo "Skipping $name (already downloaded)"
    continue
  fi
  echo "Downloading $name from $url"
  curl -fL --progress-bar "$url" -o "$target"
  curl -L "$url" -o "$target"
  echo "Saved to $target"
done
