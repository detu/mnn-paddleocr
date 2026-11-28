# mnn-paddleocr

C++ inference for **PaddleOCR PP-OCRv6** (text detection + text recognition)
on Alibaba's [MNN](https://github.com/alibaba/MNN) framework, with CPU, CUDA,
Vulkan or OpenCL backends.

Models come from the official
[PP-OCRv6 collection on Hugging Face](https://huggingface.co/collections/PaddlePaddle/pp-ocrv6)
(the `*_onnx` repos), converted to `.mnn` with `MNNConvert`.

| Tier   | Detection                     | Recognition                   |
|--------|-------------------------------|-------------------------------|
| tiny   | `PaddlePaddle/PP-OCRv6_tiny_det_onnx`   | `PaddlePaddle/PP-OCRv6_tiny_rec_onnx`   |
| small  | `PaddlePaddle/PP-OCRv6_small_det_onnx`  | `PaddlePaddle/PP-OCRv6_small_rec_onnx`  |
| medium | `PaddlePaddle/PP-OCRv6_medium_det_onnx` | `PaddlePaddle/PP-OCRv6_medium_rec_onnx` |

**Default: medium** — the largest and most accurate PP-OCRv6 tier (there is
no "large"/"server" tier in v6). `tiny` and `small` work with the same code
and the same pre/post-processing settings if you need more speed.
Medium is markedly heavier on CPU; prefer a GPU backend, or run the detector
with `--limit-type max --limit-side 960` on large photos.

Each repo holds `inference.onnx` and `inference.yml` (pre/post-processing
config; the recognizer's character dictionary is inside the rec `inference.yml`).

## Layout

```
include/ppocr/      public headers
src/mnn_runner.cpp       MNN Interpreter/Session wrapper (dynamic shapes, backend select)
src/text_detector.cpp    DetResizeForTest + NormalizeImage + DBPostProcess
src/text_recognizer.cpp  RecResizeImg + CTCLabelDecode + YAML dictionary reader
src/ocr_pipeline.cpp     det -> rotate-crop -> rec, JSON / visualization helpers
apps/ppocr_cli.cpp       command-line demo
examples/                ocr_image.cpp + sample.png + run_example.sh
tests/                   model-free unit tests of the pre/post-processing
scripts/                 download / convert / dictionary export
third_party/MNN          MNN submodule
```

## Build

Requirements: CMake ≥ 3.16, a C++17 compiler, OpenCV (core, imgproc, imgcodecs).

```bash
git clone https://github.com/detu/mnn-paddleocr && cd mnn-paddleocr
git submodule update --init --depth 1        # third_party/MNN
```

Pick **at most one** GPU backend per build (CMake stops if more than one is ON):

```bash
# CPU only
cmake -B build -DCMAKE_BUILD_TYPE=Release

# CUDA (NVIDIA)
cmake -B build -DPPOCR_USE_CUDA=ON

# Vulkan (NVIDIA / AMD / Intel; needs Vulkan SDK headers + loader)
cmake -B build -DPPOCR_USE_VULKAN=ON

# OpenCL
cmake -B build -DPPOCR_USE_OPENCL=ON

cmake --build build -j
ctest --test-dir build        # unit tests
```

Add `-DPPOCR_BUILD_CONVERTER=ON` to also build `MNNConvert` from the submodule
(`build/third_party/MNN/MNNConvert`), or install the converter with
`pip install MNN` (provides `mnnconvert`).

To use an MNN you already built and installed instead of the submodule:
`cmake -B build -DMNN_DIR=/path/to/mnn/install`. Separate backend libraries
(`libMNN_Vulkan.so`, `libMNN_CL.so`, `libMNN_Cuda_Main.so`) found next to
`libMNN.so` are linked automatically.

> **AMD (e.g. Ryzen AI Max+ 395 / Radeon 8060S):** MNN has no ROCm/HIP
> backend. Use `-DPPOCR_USE_VULKAN=ON` (Mesa RADV or AMDVLK) or
> `-DPPOCR_USE_OPENCL=ON` (ROCm's OpenCL runtime or Mesa rusticl) and run
> with `--backend vulkan` / `--backend opencl`.

## Get and convert the models

```bash
scripts/download_models.sh medium models      # medium (default) | small | tiny | all
scripts/convert_to_mnn.sh  medium models      # add --fp16 to store weights as fp16
```

This produces

```
models/PP-OCRv6_medium_det/inference.mnn
models/PP-OCRv6_medium_rec/inference.mnn
models/PP-OCRv6_medium_rec/dict.txt           # if PyYAML is installed
```

`--dict` accepts either `dict.txt` or the rec `inference.yml` directly — the
C++ side reads the `character_dict` list itself, so Python is optional.

## Example: OCR an image

`examples/ocr_image.cpp` is a minimal, commented program using the library,
and `examples/sample.png` is a small test image. One command downloads the
medium models, converts them, builds and runs it:

```bash
examples/run_example.sh                                   # CPU, examples/sample.png
examples/run_example.sh my_scan.jpg                       # your own image
CMAKE_ARGS="-DPPOCR_USE_VULKAN=ON" examples/run_example.sh examples/sample.png vulkan
```

or, once the models are converted:

```bash
./build/ocr_image examples/sample.png models cpu
```

It prints each line in reading order (top-left corner, score, text) and writes
`ocr_result.jpg` (boxes drawn) and `ocr_result.json`.

## Run (CLI)

```bash
./build/ppocr_cli \
  --det  models/PP-OCRv6_medium_det/inference.mnn \
  --rec  models/PP-OCRv6_medium_rec/inference.mnn \
  --dict models/PP-OCRv6_medium_rec/inference.yml \
  --image demo.jpg --json out.json --vis out.jpg \
  --backend vulkan --repeat 10
```

stdout gets one line per text box (`index<TAB>score<TAB>text`), stderr the
per-stage timings (the first of `--repeat` runs is treated as warm-up).

Useful options (`--help` for all):

| option | default | meaning |
|---|---|---|
| `--backend` | `cpu` | `cpu`, `cuda`, `vulkan`, `opencl`. Must be compiled in; otherwise MNN prints `Can't Find type=N backend, use 0 instead` and runs on CPU |
| `--precision` | `normal` | `low` enables fp16 compute on GPU backends |
| `--threads` | 4 | CPU threads |
| `--cache` | – | GPU kernel-tuning cache file (OpenCL/Vulkan) |
| `--limit-type` / `--limit-side` / `--max-side` | `min` / 64 / 4000 | detector input resize (PaddleOCR 3.x pipeline defaults). Use `max` / 960 for faster CPU runs on large photos |
| `--det-thresh` / `--box-thresh` / `--unclip` | 0.2 / 0.45 / 1.4 | DB post-process (from the PP-OCRv6 det `inference.yml`) |
| `--rec-batch` | 6 | recognition batch size; `1` avoids session re-allocation on GPU |
| `--rec-thresh` | 0.0 | drop lines with lower recognition score |

### Library use

```cpp
#include "ppocr/ocr_pipeline.h"

ppocr::RuntimeOptions rt;
rt.backend = ppocr::Backend::Vulkan;
ppocr::OcrPipeline ocr("det.mnn", "rec.mnn", "rec/inference.yml", rt);
for (const auto& line : ocr.run(cv::imread("page.jpg")))
    std::cout << line.text << " (" << line.rec_score << ")\n";
```

## How it maps to PaddleOCR

* **Detection** – BGR input, resized per `DetResizeForTest` to multiples of
  32, ImageNet mean/std normalisation, `[1,3,H,W]` → `[1,1,H,W]` probability
  map. `DBPostProcess`: threshold, contours, min-area boxes, fast box score,
  unclip (exact for rectangles, so no Clipper dependency), rescale, clockwise
  ordering, tiny-box filtering, reading-order sort.
* **Crop** – `get_rotate_crop_image` (perspective warp, cubic, replicate
  border); crops with height/width ≥ 1.5 are rotated 90°.
* **Recognition** – height 48, width from the batch's max aspect ratio
  (≥ 320, ≤ 3200), `(x/255-0.5)/0.5`, zero right-padding, crops sorted by
  aspect ratio and batched. CTC greedy decoding with blank = 0; the space
  character is appended when the model's class count is dictionary + 2.

Not included: the optional document-orientation / text-line-orientation
classifiers and UVDoc unwarping of the full PaddleOCR pipeline.

## License

PP-OCRv6 models are Apache-2.0 (PaddlePaddle); MNN is Apache-2.0.
The pre/post-processing is a port of PaddleOCR (Apache-2.0).
