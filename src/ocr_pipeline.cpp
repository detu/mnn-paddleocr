// SPDX-License-Identifier: Apache-2.0
#include "ppocr/ocr_pipeline.h"

#include <chrono>
#include <cstdio>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace ppocr {

cv::Mat crop_quad(const cv::Mat& bgr, const Quad& q) {
    const float w = std::max(cv::norm(q[0] - q[1]), cv::norm(q[2] - q[3]));
    const float h = std::max(cv::norm(q[0] - q[3]), cv::norm(q[1] - q[2]));
    const int cw = std::max(1, static_cast<int>(w));
    const int ch = std::max(1, static_cast<int>(h));
    cv::Point2f src[4] = {q[0], q[1], q[2], q[3]};
    cv::Point2f dst[4] = {{0.f, 0.f}, {static_cast<float>(cw), 0.f},
                          {static_cast<float>(cw), static_cast<float>(ch)},
                          {0.f, static_cast<float>(ch)}};
    cv::Mat M = cv::getPerspectiveTransform(src, dst);
    cv::Mat out;
    cv::warpPerspective(bgr, out, M, cv::Size(cw, ch), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    if (static_cast<float>(out.rows) / out.cols >= 1.5f)
        cv::rotate(out, out, cv::ROTATE_90_COUNTERCLOCKWISE);  // np.rot90
    return out;
}

OcrPipeline::OcrPipeline(const std::string& det_model, const std::string& rec_model,
                         const std::string& dict_path, const RuntimeOptions& rt,
                         const PipelineOptions& opts)
    : opts_(opts),
      det_(std::make_unique<TextDetector>(det_model, rt, opts.det)),
      rec_(std::make_unique<TextRecognizer>(rec_model, dict_path, rt, opts.rec)) {
    if (!opts.doc_ori_model.empty())
        doc_ori_ = std::make_unique<DocOrientationClassifier>(opts.doc_ori_model, rt);
    if (!opts.textline_ori_model.empty())
        textline_ori_ = std::make_unique<TextlineOrientationClassifier>(opts.textline_ori_model, rt);
}

OcrPipeline::~OcrPipeline() = default;

std::vector<OcrLine> OcrPipeline::run(const cv::Mat& input, Timing* timing, RunInfo* info) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    Timing t;
    auto t0 = clk::now();

    // 1. Whole-image orientation (optional): work on the upright image.
    int angle = 0;
    if (doc_ori_) angle = doc_ori_->classify(input).label;
    const cv::Mat upright = ori::rotate_upright(input, angle);
    auto t1 = clk::now();
    t.doc_ori_ms = ms(t0, t1);

    // 1b. Blur check and optional enhancement (upscale, then sharpen).
    const EnhanceOptions& eo = opts_.enhance;
    RunInfo ri;
    ri.doc_angle = angle;
    ri.blur_score = enhance::blur_score(upright);
    ri.blurry = ri.blur_score < eo.blur_thresh;
    ri.upscale = std::max(1.0, eo.upscale);
    cv::Mat bgr = enhance::upscale(upright, ri.upscale);
    ri.sharpened = eo.sharpen == SharpenMode::On || (eo.sharpen == SharpenMode::Auto && ri.blurry);
    if (ri.sharpened) bgr = enhance::unsharp(bgr, eo.sharpen_amount, eo.sharpen_sigma);
    auto t1b = clk::now();
    t.enhance_ms = ms(t1, t1b);

    // 2. Detection.
    std::vector<DetBox> boxes = det_->detect(bgr);
    auto t2 = clk::now();
    t.det_ms = ms(t1b, t2);

    // 3. Rotate-crop each line.
    std::vector<cv::Mat> crops;
    crops.reserve(boxes.size());
    for (const auto& b : boxes) crops.push_back(crop_quad(bgr, b.points));
    auto t3 = clk::now();
    t.crop_ms = ms(t2, t3);

    // 4. Per-line 0/180 orientation (optional).
    std::vector<bool> flipped(crops.size(), false);
    if (textline_ori_ && !crops.empty()) {
        std::vector<ClsResult> cls = textline_ori_->classify(crops);
        for (size_t i = 0; i < crops.size(); ++i) {
            if (cls[i].label == 1 && cls[i].score >= opts_.textline_ori_thresh) {
                cv::rotate(crops[i], crops[i], cv::ROTATE_180);
                flipped[i] = true;
            }
        }
    }
    auto t4 = clk::now();
    t.textline_ori_ms = ms(t3, t4);

    // 5. Recognition.
    std::vector<RecResult> rec = rec_->recognize(crops);
    auto t5 = clk::now();
    t.rec_ms = ms(t4, t5);
    t.total_ms = ms(t0, t5);

    std::vector<OcrLine> lines;
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (rec[i].score < opts_.rec_score_thresh || rec[i].text.empty()) continue;
        OcrLine l{boxes[i].points, boxes[i].score, rec[i].text, rec[i].score, flipped[i]};
        for (auto& p : l.points) {
            p *= static_cast<float>(1.0 / ri.upscale);  // undo upscale
            p = ori::to_original(p, angle, input.cols, input.rows);
        }
        lines.push_back(l);
    }
    if (timing) *timing = t;
    if (info) *info = ri;
    return lines;
}

cv::Mat draw_results(const cv::Mat& bgr, const std::vector<OcrLine>& lines) {
    cv::Mat vis = bgr.clone();
    for (size_t i = 0; i < lines.size(); ++i) {
        std::vector<cv::Point> pts;
        for (const auto& p : lines[i].points) pts.emplace_back(cvRound(p.x), cvRound(p.y));
        cv::polylines(vis, pts, true, cv::Scalar(0, 200, 0), 2);
        // cv::putText cannot render CJK; label boxes by index (text is in the JSON).
        cv::putText(vis, std::to_string(i), pts[0] + cv::Point(0, -3),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
    }
    return vis;
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

std::string to_json(const std::string& image_path, const std::vector<OcrLine>& lines,
                    const RunInfo& info) {
    std::ostringstream o;
    o << "{\n  \"input_path\": \"" << json_escape(image_path) << "\",\n  \"doc_angle\": "
      << info.doc_angle << ",\n  \"blur_score\": " << info.blur_score
      << ",\n  \"blurry\": " << (info.blurry ? "true" : "false")
      << ",\n  \"sharpened\": " << (info.sharpened ? "true" : "false")
      << ",\n  \"upscale\": " << info.upscale << ",\n  \"results\": [";
    for (size_t i = 0; i < lines.size(); ++i) {
        const auto& l = lines[i];
        o << (i ? "," : "") << "\n    {\"text\": \"" << json_escape(l.text) << "\", \"score\": "
          << l.rec_score << ", \"det_score\": " << l.det_score
          << ", \"flipped\": " << (l.flipped ? "true" : "false") << ", \"box\": [";
        for (int k = 0; k < 4; ++k)
            o << (k ? ", " : "") << "[" << cvRound(l.points[k].x) << ", " << cvRound(l.points[k].y) << "]";
        o << "]}";
    }
    o << (lines.empty() ? "" : "\n  ") << "]\n}\n";
    return o.str();
}

}  // namespace ppocr
