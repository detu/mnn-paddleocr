// SPDX-License-Identifier: Apache-2.0
// PP-OCRv6 text detection (DB) — pre/post-processing ported from
// PaddleOCR's DetResizeForTest / NormalizeImage / DBPostProcess.
#include "ppocr/text_detector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "ppocr/mnn_runner.h"

namespace ppocr {
namespace det {

cv::Size compute_resize(int h, int w, const DetOptions& o) {
    double ratio = 1.0;
    if (o.limit_type == "max") {
        if (std::max(h, w) > o.limit_side_len)
            ratio = static_cast<double>(o.limit_side_len) / std::max(h, w);
    } else if (o.limit_type == "min") {
        if (std::min(h, w) < o.limit_side_len)
            ratio = static_cast<double>(o.limit_side_len) / std::min(h, w);
    } else {
        throw std::invalid_argument("limit_type must be 'min' or 'max'");
    }
    int rh = static_cast<int>(h * ratio);
    int rw = static_cast<int>(w * ratio);

    if (std::max(rh, rw) > o.max_side_limit) {
        double r = static_cast<double>(o.max_side_limit) / std::max(rh, rw);
        rh = static_cast<int>(rh * r);
        rw = static_cast<int>(rw * r);
    }
    rh = std::max(static_cast<int>(std::round(rh / 32.0) * 32), 32);
    rw = std::max(static_cast<int>(std::round(rw / 32.0) * 32), 32);
    return {rw, rh};
}

std::vector<float> preprocess(const cv::Mat& bgr, const cv::Size& target) {
    cv::Mat resized;
    cv::resize(bgr, resized, target);
    const int H = target.height, W = target.width;
    // inference.yml: mean/std applied channel-wise on the BGR image as-is.
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> out(static_cast<size_t>(3) * H * W);
    for (int y = 0; y < H; ++y) {
        const uchar* row = resized.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = row[x * 3 + c] / 255.f;
                out[(static_cast<size_t>(c) * H + y) * W + x] = (v - mean[c]) / stdv[c];
            }
        }
    }
    return out;
}

// get_mini_boxes: minAreaRect corners ordered TL, TR, BR, BL.
static Quad mini_box(const cv::RotatedRect& rr, float& short_side) {
    cv::Point2f p[4];
    rr.points(p);
    std::sort(p, p + 4, [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });
    int i1, i2, i3, i4;
    if (p[1].y > p[0].y) { i1 = 0; i4 = 1; } else { i1 = 1; i4 = 0; }
    if (p[3].y > p[2].y) { i2 = 2; i3 = 3; } else { i2 = 3; i3 = 2; }
    short_side = std::min(rr.size.width, rr.size.height);
    return {p[i1], p[i2], p[i3], p[i4]};
}

static float box_score_fast(const cv::Mat& prob, const Quad& q) {
    const int h = prob.rows, w = prob.cols;
    float minx = q[0].x, maxx = q[0].x, miny = q[0].y, maxy = q[0].y;
    for (const auto& p : q) {
        minx = std::min(minx, p.x); maxx = std::max(maxx, p.x);
        miny = std::min(miny, p.y); maxy = std::max(maxy, p.y);
    }
    int xmin = std::clamp(static_cast<int>(std::floor(minx)), 0, w - 1);
    int xmax = std::clamp(static_cast<int>(std::ceil(maxx)), 0, w - 1);
    int ymin = std::clamp(static_cast<int>(std::floor(miny)), 0, h - 1);
    int ymax = std::clamp(static_cast<int>(std::ceil(maxy)), 0, h - 1);

    cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8UC1);
    std::vector<cv::Point> pts;
    for (const auto& p : q)
        pts.emplace_back(static_cast<int>(p.x - xmin), static_cast<int>(p.y - ymin));
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{pts}, cv::Scalar(1));
    cv::Mat roi = prob(cv::Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1));
    return static_cast<float>(cv::mean(roi, mask)[0]);
}

static float box_score_slow(const cv::Mat& prob, const std::vector<cv::Point>& contour) {
    const int h = prob.rows, w = prob.cols;
    cv::Rect br = cv::boundingRect(contour) & cv::Rect(0, 0, w, h);
    if (br.empty()) return 0.f;
    cv::Mat mask = cv::Mat::zeros(br.height, br.width, CV_8UC1);
    std::vector<cv::Point> pts;
    for (const auto& p : contour) pts.emplace_back(p.x - br.x, p.y - br.y);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{pts}, cv::Scalar(1));
    return static_cast<float>(cv::mean(prob(br), mask)[0]);
}

void sort_boxes(std::vector<DetBox>& boxes) {
    std::sort(boxes.begin(), boxes.end(), [](const DetBox& a, const DetBox& b) {
        if (a.points[0].y != b.points[0].y) return a.points[0].y < b.points[0].y;
        return a.points[0].x < b.points[0].x;
    });
    const int n = static_cast<int>(boxes.size());
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i; j >= 0; --j) {
            if (std::abs(boxes[j + 1].points[0].y - boxes[j].points[0].y) < 10 &&
                boxes[j + 1].points[0].x < boxes[j].points[0].x) {
                std::swap(boxes[j], boxes[j + 1]);
            } else {
                break;
            }
        }
    }
}

std::vector<DetBox> postprocess(const cv::Mat& prob, int src_w, int src_h,
                                const DetOptions& o) {
    CV_Assert(prob.type() == CV_32FC1);
    const int h = prob.rows, w = prob.cols;
    constexpr float kMinSize = 3.f;

    cv::Mat bitmap = prob > o.thresh;  // CV_8U, 0/255
    if (o.use_dilation) {
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, {2, 2});
        cv::dilate(bitmap, bitmap, k);
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    std::vector<DetBox> boxes;
    const size_t n = std::min(contours.size(), static_cast<size_t>(o.max_candidates));
    for (size_t i = 0; i < n; ++i) {
        const auto& c = contours[i];
        if (c.size() < 3) continue;
        cv::RotatedRect rr = cv::minAreaRect(c);
        float sside = 0.f;
        Quad q = mini_box(rr, sside);
        if (sside < kMinSize) continue;

        float score = o.slow_score ? box_score_slow(prob, c) : box_score_fast(prob, q);
        if (score < o.box_thresh) continue;

        // unclip: offsetting a rectangle by d (round joins) and taking the
        // min-area rect again yields the same rectangle grown by 2d.
        const float rw = rr.size.width, rh = rr.size.height;
        const float area = rw * rh, perim = 2.f * (rw + rh);
        if (perim <= 0.f) continue;
        const float d = area * o.unclip_ratio / perim;
        cv::RotatedRect grown(rr.center, cv::Size2f(rw + 2 * d, rh + 2 * d), rr.angle);
        Quad g = mini_box(grown, sside);
        if (sside < kMinSize + 2) continue;

        DetBox b;
        b.score = score;
        for (int k = 0; k < 4; ++k) {
            float x = std::round(g[k].x / w * src_w);
            float y = std::round(g[k].y / h * src_h);
            b.points[k] = {std::clamp(x, 0.f, static_cast<float>(src_w)),
                           std::clamp(y, 0.f, static_cast<float>(src_h))};
        }
        boxes.push_back(b);
    }

    // filter_tag_det_res: clockwise order, clip, drop tiny boxes.
    std::vector<DetBox> kept;
    for (auto& b : boxes) {
        // order_points_clockwise (sum / diff rule, as in PaddleOCR 3.x)
        const Quad p = b.points;
        int imin = 0, imax = 0;
        for (int k = 1; k < 4; ++k) {
            if (p[k].x + p[k].y < p[imin].x + p[imin].y) imin = k;
            if (p[k].x + p[k].y > p[imax].x + p[imax].y) imax = k;
        }
        if (imin != imax) {
            int rest[2], r = 0;
            for (int k = 0; k < 4; ++k)
                if (k != imin && k != imax) rest[r++] = k;
            const float d0 = p[rest[0]].y - p[rest[0]].x;
            const float d1 = p[rest[1]].y - p[rest[1]].x;
            const int tr = d0 <= d1 ? rest[0] : rest[1];
            const int bl = d0 <= d1 ? rest[1] : rest[0];
            b.points = {p[imin], p[tr], p[imax], p[bl]};
        }
        for (auto& pt : b.points) {
            pt.x = std::clamp(pt.x, 0.f, static_cast<float>(src_w - 1));
            pt.y = std::clamp(pt.y, 0.f, static_cast<float>(src_h - 1));
        }
        int bw = static_cast<int>(cv::norm(b.points[0] - b.points[1]));
        int bh = static_cast<int>(cv::norm(b.points[0] - b.points[3]));
        if (bw <= 3 || bh <= 3) continue;
        kept.push_back(b);
    }
    sort_boxes(kept);
    return kept;
}

}  // namespace det

TextDetector::TextDetector(const std::string& model_path, const RuntimeOptions& rt,
                           const DetOptions& opts)
    : opts_(opts), runner_(std::make_unique<MnnRunner>(model_path, rt)) {}

TextDetector::~TextDetector() = default;

std::vector<DetBox> TextDetector::detect(const cv::Mat& bgr, StageTiming* timing) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::invalid_argument("TextDetector expects a non-empty 8-bit BGR image");
    auto t0 = clk::now();
    cv::Size target = det::compute_resize(bgr.rows, bgr.cols, opts_);
    std::vector<float> input = det::preprocess(bgr, target);
    auto t1 = clk::now();

    std::vector<int> oshape;
    std::vector<float> out = runner_->run(input, {1, 3, target.height, target.width}, oshape);
    auto t2 = clk::now();

    if (oshape.size() < 2) throw std::runtime_error("unexpected det output rank");
    const int oh = oshape[oshape.size() - 2];
    const int ow = oshape[oshape.size() - 1];
    // Output is [1, 1, H, W]; take the first channel.
    cv::Mat prob(oh, ow, CV_32FC1, out.data());
    std::vector<DetBox> boxes = det::postprocess(prob, bgr.cols, bgr.rows, opts_);
    auto t3 = clk::now();
    if (timing) *timing = {ms(t0, t1), ms(t1, t2), ms(t2, t3)};
    return boxes;
}

}  // namespace ppocr
