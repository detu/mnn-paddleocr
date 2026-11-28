// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ppocr/enhance.h"
#include "ppocr/orientation.h"
#include "ppocr/text_detector.h"
#include "ppocr/text_recognizer.h"
#include "ppocr/types.h"

namespace ppocr {

struct PipelineOptions {
    DetOptions det;
    RecOptions rec;
    EnhanceOptions enhance;  // blur score, sharpening, upscaling (all optional)
    float rec_score_thresh = 0.0f;  // PaddleOCR 3.x default text_rec_score_thresh

    // Optional orientation models (empty path = disabled).
    std::string doc_ori_model;       // PP-LCNet_x1_0_doc_ori: whole image 0/90/180/270
    std::string textline_ori_model;  // PP-LCNet_x1_0_textline_ori: each line 0/180
    float textline_ori_thresh = 0.0f;  // flip a line only if P(180) >= this
};

// Wall-clock time of each pipeline step, in milliseconds, in execution order.
struct Timing {
    double doc_ori_ms = 0;       // page orientation + rotation (0 if disabled)
    double enhance_ms = 0;       // blur score, upscale, sharpen
    StageTiming det;             // detection: resize/normalize | MNN | DB post-process
    double crop_ms = 0;          // rotate-crop of every line
    double textline_ori_ms = 0;  // per-line 0/180 check (0 if disabled)
    StageTiming rec;             // recognition: resize/pad/batch | MNN | CTC decode
    double total_ms = 0;
    bool doc_ori_enabled = false, textline_ori_enabled = false;

    double det_ms() const { return det.total(); }
    double rec_ms() const { return rec.total(); }
    Timing& operator+=(const Timing& o);
    Timing& operator/=(double n);
};

// Multi-line, aligned breakdown of a Timing (for logs / the demo apps).
std::string format_timing(const Timing& t);

// Per-image facts reported alongside the OCR lines.
struct RunInfo {
    int doc_angle = 0;         // from the document-orientation model (0 if disabled)
    double blur_score = 0.0;   // enhance::blur_score of the upright input
    bool blurry = false;       // blur_score < EnhanceOptions::blur_thresh
    bool sharpened = false;    // unsharp mask was applied
    double upscale = 1.0;      // factor applied before detection
};

// Rotate-crop a quadrilateral to an upright patch (get_rotate_crop_image).
cv::Mat crop_quad(const cv::Mat& bgr, const Quad& q);

class OcrPipeline {
public:
    OcrPipeline(const std::string& det_model, const std::string& rec_model,
                const std::string& dict_path, const RuntimeOptions& rt,
                const PipelineOptions& opts = {});
    ~OcrPipeline();

    // Boxes are returned in the coordinates of the input image, even when it
    // was rotated (document orientation) or upscaled internally.
    std::vector<OcrLine> run(const cv::Mat& bgr, Timing* timing = nullptr,
                             RunInfo* info = nullptr);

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
                    const RunInfo& info = {});

}  // namespace ppocr
