#!/usr/bin/env bash
# End-to-end example: download PP-OCRv6 medium, convert to MNN, build, OCR an image.
#   usage: examples/run_example.sh [image] [backend]
#   e.g.   examples/run_example.sh examples/sample.png vulkan
# For a GPU backend, configure the build with the matching option first, e.g.
#   CMAKE_ARGS="-DPPOCR_USE_VULKAN=ON" examples/run_example.sh examples/sample.png vulkan
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${1:-examples/sample.png}"
BACKEND="${2:-cpu}"

[[ -f third_party/MNN/CMakeLists.txt ]] || git submodule update --init --depth 1

# 1. Models (skipped if already present)
scripts/download_models.sh medium models
if [[ ! -f models/PP-OCRv6_medium_rec/inference.mnn || ! -f models/PP-LCNet_x1_0_textline_ori/inference.mnn ]]; then
  scripts/convert_to_mnn.sh medium models
fi

# 2. Build
cmake -B build -DCMAKE_BUILD_TYPE=Release ${CMAKE_ARGS:-}
cmake --build build -j"$(nproc)" --target ocr_image

# 3. OCR
./build/ocr_image "$IMAGE" models "$BACKEND"
