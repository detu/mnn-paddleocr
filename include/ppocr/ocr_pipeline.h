// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ppocr/orientation.h"
#include "ppocr/text_detector.h"
#include "ppocr/text_recognizer.h"
#include "ppocr/types.h"

namespace ppocr {

struct PipelineOptions {
    DetOptions det;
    RecOptions rec;
    float rec_score_thresh = 0.0f;  // PaddleOCR 3.x default text_rec_score_thresh

    // Optional orientation models (empty path = disabled).
    std::string doc_ori_model;       // PP-LCNet_x1_0_doc_ori: whole image 0/90/180/270
    std::string textline_ori_model;  // PP-LCNet_x1_0_textline_ori: each line 0/180
    float textline_ori_thresh = 0.0f;  // flip a line only if P(180) >= this
};

struct Timing {
    double doc_ori_ms = 0, det_ms = 0, crop_ms = 0, textline_ori_ms = 0, rec_ms = 0, total_ms = 0;
};

// Rotate-crop a quadrilateral to an upright patch (get_rotate_crop_image).
cv::Mat crop_quad(const cv::Mat& bgr, const Quad& q);

class OcrPipeline {
public:
    OcrPipeline(const std::string& det_model, const std::string& rec_model,
                const std::string& dict_path, const RuntimeOptions& rt,
                const PipelineOptions& opts = {});
    ~OcrPipeline();

    // Boxes are returned in the coordinates of the input image, even when the
    // document-orientation model rotated it; `doc_angle` receives that angle.
    std::vector<OcrLine> run(const cv::Mat& bgr, Timing* timing = nullptr,
                             int* doc_angle = nullptr);

private:
    PipelineOptions opts_;
    std::unique_ptr<DocOrientationClassifier> doc_ori_;
    std::unique_ptr<TextlineOrientationClassifier> textline_ori_;
    std::unique_ptr<TextDetector> det_;
    std::unique_ptr<TextRecognizer> rec_;
};

// Helpers for the demo app.
cv::Mat draw_results(const cv::Mat& bgr, const std::vector<OcrLine>& lines);
std::string to_json(const std::string& image_path, const std::vector<OcrLine>& lines,
                    int doc_angle = 0);

}  // namespace ppocr
