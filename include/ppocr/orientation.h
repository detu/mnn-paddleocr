// SPDX-License-Identifier: Apache-2.0
// Optional orientation classifiers used by the PaddleOCR 3.x OCR pipeline:
//   * PP-LCNet_x1_0_doc_ori       — whole image: 0 / 90 / 180 / 270 degrees
//   * PP-LCNet_x1_0_textline_ori  — each text-line crop: 0 / 180 degrees
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ppocr/types.h"

namespace ppocr {

class MnnRunner;

struct ClsResult {
    int label = 0;      // class index
    float score = 0.f;  // its probability
};

namespace ori {

// Preprocessing (exposed for tests). Input is 8-bit BGR; the classifiers were
// trained on RGB, ImageNet mean/std. Writes 3 x H x W (CHW) floats.
void preprocess_textline(const cv::Mat& bgr, float* dst);  // resize to 160x80
void preprocess_doc(const cv::Mat& bgr, float* dst);       // short side 256, center crop 224

// Undo a document rotation: returns the upright image for a doc_ori angle
// (0, 90, 180 or 270), following PaddleX (rotate counter-clockwise by angle).
cv::Mat rotate_upright(const cv::Mat& img, int angle);

// Map a point from the upright image back to the original image.
// (w, h) = size of the ORIGINAL image.
cv::Point2f to_original(const cv::Point2f& p, int angle, int w, int h);

}  // namespace ori

class DocOrientationClassifier {
public:
    DocOrientationClassifier(const std::string& model_path, const RuntimeOptions& rt);
    ~DocOrientationClassifier();
    // Returns the angle in degrees (0, 90, 180, 270) and its score.
    ClsResult classify(const cv::Mat& bgr);

private:
    std::unique_ptr<MnnRunner> runner_;
};

class TextlineOrientationClassifier {
public:
    TextlineOrientationClassifier(const std::string& model_path, const RuntimeOptions& rt,
                                  int batch_size = 8);
    ~TextlineOrientationClassifier();
    // label 0 = upright, 1 = upside down (180 degrees).
    std::vector<ClsResult> classify(const std::vector<cv::Mat>& crops);

private:
    std::unique_ptr<MnnRunner> runner_;
    int batch_size_;
};

}  // namespace ppocr
