// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ppocr/types.h"

namespace ppocr {

class MnnRunner;

struct DetOptions {
    // DetResizeForTest. PaddleOCR 3.x OCR pipeline default is limit_type
    // "min" with limit_side_len 64 and max_side_limit 4000.
    std::string limit_type = "min";  // "min" or "max"
    int limit_side_len = 64;
    int max_side_limit = 4000;

    // DBPostProcess (values from PP-OCRv6_*_det inference.yml).
    float thresh = 0.2f;
    float box_thresh = 0.45f;
    float unclip_ratio = 1.4f;
    int max_candidates = 3000;
    bool use_dilation = false;
    bool slow_score = false;  // "slow" = polygon score, default "fast" = box score
};

// Pre/post-processing helpers, exposed for testing.
namespace det {

// Returns the target (h, w) for DetResizeForTest, both multiples of 32.
cv::Size compute_resize(int h, int w, const DetOptions& o);

// Float NCHW BGR tensor normalized with ImageNet mean/std (as in inference.yml).
std::vector<float> preprocess(const cv::Mat& bgr, const cv::Size& target);

// DB post-process on a probability map of size (map_h, map_w); boxes are
// rescaled to (src_w, src_h) and sorted in reading order.
std::vector<DetBox> postprocess(const cv::Mat& prob, int src_w, int src_h,
                                const DetOptions& o);

// PaddleOCR sorted_boxes(): top-to-bottom, left-to-right.
void sort_boxes(std::vector<DetBox>& boxes);

}  // namespace det

class TextDetector {
public:
    TextDetector(const std::string& model_path, const RuntimeOptions& rt,
                 const DetOptions& opts = {});
    ~TextDetector();

    std::vector<DetBox> detect(const cv::Mat& bgr, StageTiming* timing = nullptr);

    DetOptions& options() { return opts_; }

private:
    DetOptions opts_;
    std::unique_ptr<MnnRunner> runner_;
};

}  // namespace ppocr
