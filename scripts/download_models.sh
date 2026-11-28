#!/usr/bin/env bash
# Download the PP-OCRv6 ONNX models from Hugging Face.
#   usage: scripts/download_models.sh [medium|small|tiny|all] [out_dir]   (default: medium)
# Files land in <out_dir>/PP-OCRv6_<tier>_{det,rec}/{inference.onnx,inference.yml}
set -euo pipefail

TIER="${1:-medium}"
OUT="${2:-models}"
HF="${HF_ENDPOINT:-https://huggingface.co}"

case "$TIER" in
  all) TIERS=(tiny small medium) ;;
  tiny|small|medium) TIERS=("$TIER") ;;
  *) echo "tier must be tiny|small|medium|all" >&2; exit 1 ;;
esac

for t in "${TIERS[@]}"; do
  for task in det rec; do
    name="PP-OCRv6_${t}_${task}"
    repo="PaddlePaddle/${name}_onnx"
    dst="${OUT}/${name}"
    mkdir -p "$dst"
    for f in inference.onnx inference.yml; do
      if [[ -s "$dst/$f" ]]; then echo "skip $dst/$f"; continue; fi
      echo "fetch ${repo}/${f}"
      curl -fL --retry 3 -o "$dst/$f" "${HF}/${repo}/resolve/main/${f}"
    done
  done
done
echo "done -> ${OUT}"
