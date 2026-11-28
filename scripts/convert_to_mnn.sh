#!/usr/bin/env bash
# Convert the downloaded PP-OCRv6 ONNX models to MNN and export the
# recognition dictionary.
#   usage: scripts/convert_to_mnn.sh [medium|small|tiny|all] [models_dir] [--fp16]   (default: medium)
#
# Needs an MNN converter on PATH:
#   * `MNNConvert` from an MNN build with -DMNN_BUILD_CONVERTER=ON
#     (or this project with -DPPOCR_BUILD_CONVERTER=ON), or
#   * `mnnconvert` from `pip install MNN`.
# Override with MNNCONVERT=/path/to/MNNConvert.
set -euo pipefail

TIER="${1:-medium}"
DIR="${2:-models}"
EXTRA=()
[[ "${3:-}" == "--fp16" ]] && EXTRA+=(--fp16)

CONV="${MNNCONVERT:-}"
if [[ -z "$CONV" ]]; then
  for c in MNNConvert mnnconvert build/third_party/MNN/MNNConvert; do
    if command -v "$c" >/dev/null 2>&1 || [[ -x "$c" ]]; then CONV="$c"; break; fi
  done
fi
[[ -n "$CONV" ]] || { echo "MNNConvert not found (set MNNCONVERT=...)" >&2; exit 1; }

case "$TIER" in
  all) TIERS=(tiny small medium) ;;
  *) TIERS=("$TIER") ;;
esac

HERE="$(cd "$(dirname "$0")" && pwd)"
for t in "${TIERS[@]}"; do
  for task in det rec; do
    d="${DIR}/PP-OCRv6_${t}_${task}"
    [[ -f "$d/inference.onnx" ]] || { echo "missing $d/inference.onnx (run download_models.sh)" >&2; exit 1; }
    echo "convert $d"
    "$CONV" -f ONNX --modelFile "$d/inference.onnx" --MNNModel "$d/inference.mnn" \
      --bizCode ppocr "${EXTRA[@]}"
  done
  rec="${DIR}/PP-OCRv6_${t}_rec"
  if command -v python3 >/dev/null 2>&1 && python3 -c "import yaml" 2>/dev/null; then
    python3 "$HERE/export_dict.py" "$rec/inference.yml" "$rec/dict.txt"
  else
    echo "note: PyYAML not available; pass $rec/inference.yml directly as --dict"
  fi
done

# Orientation classifiers, if downloaded.
for name in PP-LCNet_x1_0_doc_ori PP-LCNet_x1_0_textline_ori; do
  d="${DIR}/${name}"
  [[ -f "$d/inference.onnx" ]] || continue
  echo "convert $d"
  "$CONV" -f ONNX --modelFile "$d/inference.onnx" --MNNModel "$d/inference.mnn" \
    --bizCode ppocr "${EXTRA[@]}"
done
