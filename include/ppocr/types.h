// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ppocr {

// Quadrilateral text box in original-image pixel coordinates,
// ordered top-left, top-right, bottom-right, bottom-left.
using Quad = std::array<cv::Point2f, 4>;

struct DetBox {
    Quad points;
    float score = 0.f;
};

struct RecResult {
    std::string text;
    float score = 0.f;
};

struct OcrLine {
    Quad points;
    float det_score = 0.f;
    std::string text;
    float rec_score = 0.f;
    bool flipped = false;  // text-line classifier rotated this crop by 180 degrees
};

// Split of one model stage into pre-processing, MNN inference (including
// host<->device copies) and post-processing, in milliseconds.
struct StageTiming {
    double pre_ms = 0, infer_ms = 0, post_ms = 0;
    double total() const { return pre_ms + infer_ms + post_ms; }
};

enum class Backend { CPU, CUDA, Vulkan, OpenCL };

enum class Precision { Normal, High, Low };

struct RuntimeOptions {
    Backend backend = Backend::CPU;
    Precision precision = Precision::Normal;
    int num_threads = 4;
    // Optional cache file for GPU kernel tuning (OpenCL / Vulkan).
    std::string cache_file;
};

Backend parse_backend(const std::string& name);
const char* backend_name(Backend b);
Precision parse_precision(const std::string& name);

}  // namespace ppocr
