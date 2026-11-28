// SPDX-License-Identifier: Apache-2.0
#include "ppocr/orientation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "ppocr/mnn_runner.h"

namespace ppocr {
namespace ori {
namespace {

constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};  // RGB
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

// `img` is BGR of size W x H; writes RGB-normalized CHW.
void to_chw_rgb(const cv::Mat& img, float* dst) {
    const int H = img.rows, W = img.cols;
    for (int y = 0; y < H; ++y) {
        const uchar* row = img.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float v = row[x * 3 + (2 - c)] / 255.f;  // BGR -> RGB
                dst[(static_cast<size_t>(c) * H + y) * W + x] = (v - kMean[c]) / kStd[c];
            }
        }
    }
}

ClsResult argmax_softmax(float* p, int C) {
    float s = 0.f;
    for (int c = 0; c < C; ++c) s += p[c];
    if (std::fabs(s - 1.f) > 1e-2f) {  // logits -> probabilities
        const float m = *std::max_element(p, p + C);
        float z = 0.f;
        for (int c = 0; c < C; ++c) z += (p[c] = std::exp(p[c] - m));
        for (int c = 0; c < C; ++c) p[c] /= z;
    }
    const int k = static_cast<int>(std::max_element(p, p + C) - p);
    return {k, p[k]};
}

}  // namespace

void preprocess_textline(const cv::Mat& bgr, float* dst) {
    cv::Mat r;
    cv::resize(bgr, r, cv::Size(160, 80));  // ResizeImage size [160, 80] (w, h)
    to_chw_rgb(r, dst);
}

void preprocess_doc(const cv::Mat& bgr, float* dst) {
    // ResizeImage resize_short 256, then CropImage 224 (center).
    const double ratio = 256.0 / std::min(bgr.rows, bgr.cols);
    const int w = std::max(224, static_cast<int>(std::round(bgr.cols * ratio)));
    const int h = std::max(224, static_cast<int>(std::round(bgr.rows * ratio)));
    cv::Mat r;
    cv::resize(bgr, r, cv::Size(w, h));
    const int x0 = (w - 224) / 2, y0 = (h - 224) / 2;
    to_chw_rgb(r(cv::Rect(x0, y0, 224, 224)), dst);
}

cv::Mat rotate_upright(const cv::Mat& img, int angle) {
    cv::Mat out;
    switch (angle) {
        case 0: return img;
        case 90: cv::rotate(img, out, cv::ROTATE_90_COUNTERCLOCKWISE); break;
        case 180: cv::rotate(img, out, cv::ROTATE_180); break;
        case 270: cv::rotate(img, out, cv::ROTATE_90_CLOCKWISE); break;
        default: throw std::invalid_argument("angle must be 0/90/180/270");
    }
    return out;
}

cv::Point2f to_original(const cv::Point2f& p, int angle, int w, int h) {
    switch (angle) {
        case 90: return {static_cast<float>(w) - p.y, p.x};
        case 180: return {static_cast<float>(w) - p.x, static_cast<float>(h) - p.y};
        case 270: return {p.y, static_cast<float>(h) - p.x};
        default: return p;
    }
}

}  // namespace ori

DocOrientationClassifier::DocOrientationClassifier(const std::string& model_path,
                                                   const RuntimeOptions& rt)
    : runner_(std::make_unique<MnnRunner>(model_path, rt)) {}
DocOrientationClassifier::~DocOrientationClassifier() = default;

ClsResult DocOrientationClassifier::classify(const cv::Mat& bgr) {
    std::vector<float> in(3 * 224 * 224);
    ori::preprocess_doc(bgr, in.data());
    std::vector<int> oshape;
    std::vector<float> out = runner_->run(in, {1, 3, 224, 224}, oshape);
    if (out.size() != 4) throw std::runtime_error("doc_ori model: expected 4 classes");
    ClsResult r = ori::argmax_softmax(out.data(), 4);
    r.label *= 90;  // label list '0', '90', '180', '270'
    return r;
}

TextlineOrientationClassifier::TextlineOrientationClassifier(const std::string& model_path,
                                                             const RuntimeOptions& rt,
                                                             int batch_size)
    : runner_(std::make_unique<MnnRunner>(model_path, rt)), batch_size_(std::max(1, batch_size)) {}
TextlineOrientationClassifier::~TextlineOrientationClassifier() = default;

std::vector<ClsResult> TextlineOrientationClassifier::classify(const std::vector<cv::Mat>& crops) {
    const int n = static_cast<int>(crops.size());
    std::vector<ClsResult> res(n);
    constexpr size_t per = 3 * 80 * 160;
    for (int beg = 0; beg < n; beg += batch_size_) {
        const int b = std::min(batch_size_, n - beg);
        std::vector<float> in(per * b);
        for (int i = 0; i < b; ++i) ori::preprocess_textline(crops[beg + i], in.data() + per * i);
        std::vector<int> oshape;
        std::vector<float> out = runner_->run(in, {b, 3, 80, 160}, oshape);
        if (out.size() != static_cast<size_t>(b) * 2)
            throw std::runtime_error("textline_ori model: expected 2 classes");
        for (int i = 0; i < b; ++i) res[beg + i] = ori::argmax_softmax(out.data() + 2 * i, 2);
    }
    return res;
}

}  // namespace ppocr
