// SPDX-License-Identifier: Apache-2.0
// Optional image enhancement for blurry / low-resolution input.
#pragma once

#include <string>

#include <opencv2/core.hpp>

namespace ppocr {

enum class SharpenMode { Off, On, Auto };
SharpenMode parse_sharpen(const std::string& s);  // "off" | "on" | "auto"
const char* sharpen_name(SharpenMode m);

struct EnhanceOptions {
    // Blur score below this => image counts as blurry (warning, and
    // sharpening when sharpen == Auto). Tune for your images.
    double blur_thresh = 100.0;

    SharpenMode sharpen = SharpenMode::Off;
    double sharpen_amount = 1.0;  // unsharp-mask strength
    double sharpen_sigma = 1.0;   // Gaussian sigma in pixels (of the upscaled image)

    // Enlarge the image before detection (1 = off). Helps small, soft text;
    // boxes are mapped back to input coordinates.
    double upscale = 1.0;
};

namespace enhance {

// Variance of the Laplacian of the grey image, computed at a fixed working
// size (longest side shrunk to <= 1024) so scores are comparable between
// images. Higher = sharper. Typical sharp document photos score in the
// hundreds or more; strongly blurred ones fall below ~50. Pages with very
// little text also score low, so calibrate `blur_thresh` on your own data.
double blur_score(const cv::Mat& bgr);

// Unsharp mask: out = img + amount * (img - GaussianBlur(img, sigma)).
cv::Mat unsharp(const cv::Mat& bgr, double amount, double sigma);

// Bicubic enlargement by `factor` (returns the input if factor <= 1).
cv::Mat upscale(const cv::Mat& bgr, double factor);

}  // namespace enhance
}  // namespace ppocr
