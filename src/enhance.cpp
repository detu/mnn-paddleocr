// SPDX-License-Identifier: Apache-2.0
#include "ppocr/enhance.h"

#include <algorithm>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace ppocr {

SharpenMode parse_sharpen(const std::string& s) {
    if (s == "off") return SharpenMode::Off;
    if (s == "on") return SharpenMode::On;
    if (s == "auto") return SharpenMode::Auto;
    throw std::invalid_argument("sharpen must be off|on|auto, got " + s);
}

const char* sharpen_name(SharpenMode m) {
    switch (m) {
        case SharpenMode::Off: return "off";
        case SharpenMode::On: return "on";
        case SharpenMode::Auto: return "auto";
    }
    return "?";
}

namespace enhance {

double blur_score(const cv::Mat& bgr) {
    CV_Assert(!bgr.empty());
    cv::Mat gray;
    if (bgr.channels() == 3) cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    else gray = bgr;
    const int longest = std::max(gray.rows, gray.cols);
    if (longest > 1024) {
        const double s = 1024.0 / longest;
        cv::resize(gray, gray, cv::Size(), s, s, cv::INTER_AREA);
    }
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

cv::Mat unsharp(const cv::Mat& bgr, double amount, double sigma) {
    if (amount <= 0.0 || sigma <= 0.0) return bgr;
    cv::Mat blurred, out;
    cv::GaussianBlur(bgr, blurred, cv::Size(0, 0), sigma);
    cv::addWeighted(bgr, 1.0 + amount, blurred, -amount, 0.0, out);  // saturates to 8-bit
    return out;
}

cv::Mat upscale(const cv::Mat& bgr, double factor) {
    if (factor <= 1.0) return bgr;
    cv::Mat out;
    cv::resize(bgr, out, cv::Size(), factor, factor, cv::INTER_CUBIC);
    return out;
}

}  // namespace enhance
}  // namespace ppocr
