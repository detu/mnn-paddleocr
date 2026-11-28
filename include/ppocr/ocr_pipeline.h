// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ppocr/text_detector.h"
#include "ppocr/text_recognizer.h"
#include "ppocr/types.h"

namespace ppocr {

struct PipelineOptions {
    DetOptions det;
    RecOptions rec;
    float rec_score_thresh = 0.0f;  // PaddleOCR 3.x default text_rec_score_thresh
};

struct Timing {
    double det_ms = 0, crop_ms = 0, rec_ms = 0, total_ms = 0;
};

// Rotate-crop a quadrilateral to an upright patch (get_rotate_crop_image).
cv::Mat crop_quad(const cv::Mat& bgr, const Quad& q);

class OcrPipeline {
public:
    OcrPipeline(const std::string& det_model, const std::string& rec_model,
                const std::string& dict_path, const RuntimeOptions& rt,
                const PipelineOptions& opts = {});
    ~OcrPipeline();

    std::vector<OcrLine> run(const cv::Mat& bgr, Timing* timing = nullptr);

private:
    PipelineOptions opts_;
    std::unique_ptr<TextDetector> det_;
    std::unique_ptr<TextRecognizer> rec_;
};

// Helpers for the demo app.
cv::Mat draw_results(const cv::Mat& bgr, const std::vector<OcrLine>& lines);
std::string to_json(const std::string& image_path, const std::vector<OcrLine>& lines);

}  // namespace ppocr
