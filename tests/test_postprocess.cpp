// SPDX-License-Identifier: Apache-2.0
// Model-free unit tests for the pre/post-processing (no MNN model needed).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "ppocr/ocr_pipeline.h"
#include "ppocr/enhance.h"
#include "ppocr/orientation.h"
#include "ppocr/text_detector.h"
#include "ppocr/text_recognizer.h"

static int g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

using namespace ppocr;

static void test_resize() {
    DetOptions o;  // min / 64 / 4000
    cv::Size s = det::compute_resize(720, 1280, o);
    CHECK(s.height == 736 && s.width == 1280);
    s = det::compute_resize(20, 100, o);  // upscale so the short side is 64
    CHECK(s.height == 64 && s.width == 320);
    s = det::compute_resize(3000, 8000, o);  // capped by max_side_limit
    CHECK(s.width == 4000 && s.height == 1504);
    o.limit_type = "max";
    o.limit_side_len = 960;
    s = det::compute_resize(1080, 1920, o);
    CHECK(s.width == 960 && s.height == 544);
}

static void test_db_postprocess() {
    // Two synthetic text lines on a 320x160 map; source image is 2x larger.
    cv::Mat prob = cv::Mat::zeros(160, 320, CV_32FC1);
    cv::rectangle(prob, cv::Rect(20, 20, 200, 20), cv::Scalar(0.9), cv::FILLED);
    cv::rectangle(prob, cv::Rect(30, 100, 120, 16), cv::Scalar(0.8), cv::FILLED);
    cv::rectangle(prob, cv::Rect(250, 120, 2, 2), cv::Scalar(0.9), cv::FILLED);  // too small
    DetOptions o;
    auto boxes = det::postprocess(prob, 640, 320, o);
    CHECK(boxes.size() == 2);
    if (boxes.size() == 2) {
        // reading order: first line on top
        CHECK(boxes[0].points[0].y < boxes[1].points[0].y);
        CHECK(std::fabs(boxes[0].score - 0.9f) < 1e-3f);
        // TL corner moves outwards from (40,40) by the unclip distance.
        const float w = 200, h = 20;  // minAreaRect of the pixel blob ~ (199x19)
        const float d = (w * h) * 1.4f / (2 * (w + h));
        CHECK(boxes[0].points[0].x < 40 && boxes[0].points[0].x > 40 - 2 * (d + 2) * 2);
        // clockwise TL, TR, BR, BL
        CHECK(boxes[0].points[1].x > boxes[0].points[0].x);
        CHECK(boxes[0].points[2].y > boxes[0].points[1].y);
        CHECK(boxes[0].points[3].x < boxes[0].points[2].x);
    }
}

static void test_sort_boxes() {
    auto mk = [](float x, float y) {
        DetBox b;
        b.points = {cv::Point2f(x, y), cv::Point2f(x + 10, y), cv::Point2f(x + 10, y + 5),
                    cv::Point2f(x, y + 5)};
        return b;
    };
    std::vector<DetBox> v = {mk(100, 52), mk(10, 50), mk(5, 10)};
    det::sort_boxes(v);
    CHECK(v[0].points[0].x == 5);
    CHECK(v[1].points[0].x == 10);  // same line (dy < 10), left first
    CHECK(v[2].points[0].x == 100);
}

static void test_ctc() {
    CharDict d = CharDict::from_list({"a", "b", "c"});
    d.fit_to_model(5);  // blank + 3 + space
    CHECK(d.size() == 5 && d.at(4) == " ");
    // T=6 path: a a blank b space c -> "ab c"
    const int T = 6, C = 5;
    int path[T] = {1, 1, 0, 2, 4, 3};
    std::vector<float> p(T * C, 0.f);
    for (int t = 0; t < T; ++t) p[t * C + path[t]] = 0.8f, p[t * C + (path[t] + 1) % C] = 0.2f;
    RecResult r = rec::ctc_decode(p.data(), T, C, d);
    CHECK(r.text == "ab c");
    CHECK(std::fabs(r.score - 0.8f) < 1e-5f);

    CharDict d2 = CharDict::from_list({"a", "b"});
    bool threw = false;
    try { d2.fit_to_model(10); } catch (...) { threw = true; }
    CHECK(threw);
}

static void test_yaml_dict() {
    const std::string y =
        "PostProcess:\n"
        "  name: CTCLabelDecode\n"
        "  character_dict:\n"
        "  - '!'\n"
        "  - ''''\n"
        "  - '\"'\n"
        "  - \\\n"
        "  - a\n"
        "  - '0'\n"
        "  - \"\\u4E00\"\n"
        "  - 中\n"
        "  - ' '\n"
        "  - '-'\n"
        "PreProcess:\n"
        "  x: 1\n";
    auto v = rec::parse_yaml_char_dict(y);
    const std::vector<std::string> want = {"!", "'", "\"", "\\", "a", "0", "一", "中", " ", "-"};
    CHECK(v == want);

}

// Optional: test_postprocess inference.yml dict.txt — the C++ YAML reader must
// agree with the dict.txt written by scripts/export_dict.py (PyYAML).
static void test_yaml_vs_txt(const char* yml, const char* txt) {
    CharDict a = CharDict::load(yml);
    CharDict b = CharDict::load(txt);
    std::printf("yml: %zu entries, txt: %zu entries\n", a.size() - 1, b.size() - 1);
    CHECK(a.size() == b.size());
    size_t mism = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) mism += a.at(i) != b.at(i);
    CHECK(mism == 0);
}

static void test_rec_resize() {
    cv::Mat img(30, 60, CV_8UC3, cv::Scalar(255, 255, 255));
    std::vector<float> buf(3 * 48 * 320, -9.f);
    rec::resize_norm(img, 48, 320, buf.data());
    CHECK(std::fabs(buf[0] - 1.f) < 1e-5f);      // white -> +1
    CHECK(buf[95] == 1.f && buf[96] == 0.f);     // width ceil(48*2)=96, zero pad after
}

static void test_crop() {
    cv::Mat img(100, 200, CV_8UC3, cv::Scalar(0, 0, 0));
    Quad q = {cv::Point2f(10, 10), cv::Point2f(110, 10), cv::Point2f(110, 30), cv::Point2f(10, 30)};
    cv::Mat c = crop_quad(img, q);
    CHECK(c.cols == 100 && c.rows == 20);
    Quad tall = {cv::Point2f(10, 10), cv::Point2f(30, 10), cv::Point2f(30, 90), cv::Point2f(10, 90)};
    c = crop_quad(img, tall);
    CHECK(c.cols == 80 && c.rows == 20);  // rotated
}

static void test_orientation() {
    // A page photographed rotated 90 deg clockwise; doc_ori would report 90.
    cv::Mat page(100, 200, CV_8UC3, cv::Scalar(0, 0, 0));
    page.at<cv::Vec3b>(10, 150) = cv::Vec3b(255, 255, 255);  // marker at (x=150, y=10)
    for (int angle : {90, 180, 270}) {
        cv::Mat shot;  // what the camera saw
        if (angle == 90) cv::rotate(page, shot, cv::ROTATE_90_CLOCKWISE);
        if (angle == 180) cv::rotate(page, shot, cv::ROTATE_180);
        if (angle == 270) cv::rotate(page, shot, cv::ROTATE_90_COUNTERCLOCKWISE);
        cv::Mat up = ori::rotate_upright(shot, angle);
        CHECK(up.size() == page.size());
        CHECK(cv::norm(up, page, cv::NORM_INF) == 0);
        // marker pixel centre in the upright image -> back into the shot
        cv::Point2f o = ori::to_original({150.5f, 10.5f}, angle, shot.cols, shot.rows);
        cv::Point po(static_cast<int>(o.x), static_cast<int>(o.y));
        CHECK(po.x >= 0 && po.y >= 0 && po.x < shot.cols && po.y < shot.rows);
        if (po.x >= 0 && po.y >= 0 && po.x < shot.cols && po.y < shot.rows)
            CHECK(shot.at<cv::Vec3b>(po)[0] == 255);
    }
    CHECK(ori::rotate_upright(page, 0).data == page.data);

    // Preprocessing: RGB order + ImageNet normalisation, fixed sizes.
    cv::Mat red(30, 300, CV_8UC3, cv::Scalar(0, 0, 255));  // BGR red
    std::vector<float> t(3 * 80 * 160);
    ori::preprocess_textline(red, t.data());
    CHECK(std::fabs(t[0] - (1.f - 0.485f) / 0.229f) < 1e-4f);              // R channel first
    CHECK(std::fabs(t[80 * 160] - (0.f - 0.456f) / 0.224f) < 1e-4f);       // G
    std::vector<float> d(3 * 224 * 224);
    ori::preprocess_doc(red, d.data());  // short side 30 -> 256, width 2560, centre crop
    CHECK(std::fabs(d[0] - (1.f - 0.485f) / 0.229f) < 1e-4f);
}

static void test_enhance() {
    // Synthetic "text": thin dark strokes on white.
    cv::Mat img(200, 400, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int i = 0; i < 12; ++i)
        cv::putText(img, "Ab12", {10 + (i % 4) * 95, 40 + (i / 4) * 60}, cv::FONT_HERSHEY_SIMPLEX,
                    1.0, cv::Scalar(0, 0, 0), 2);
    cv::Mat soft;
    cv::GaussianBlur(img, soft, cv::Size(0, 0), 2.0);
    const double s_sharp = enhance::blur_score(img), s_soft = enhance::blur_score(soft);
    std::printf("blur score sharp %.1f, blurred %.1f\n", s_sharp, s_soft);
    CHECK(s_sharp > 100.0);
    CHECK(s_soft < 100.0);
    CHECK(s_sharp > 5 * s_soft);

    // Score is computed at a fixed working size: a 4x larger copy scores similarly.
    cv::Mat big;
    cv::resize(img, big, cv::Size(), 4.0, 4.0, cv::INTER_CUBIC);
    CHECK(enhance::blur_score(big) > 100.0);

    // Unsharp mask makes the blurred image measurably sharper; amount 0 is a no-op.
    cv::Mat us = enhance::unsharp(soft, 1.5, 2.0);
    CHECK(enhance::blur_score(us) > 2 * s_soft);
    CHECK(enhance::unsharp(soft, 0.0, 1.0).data == soft.data);

    cv::Mat up = enhance::upscale(img, 2.0);
    CHECK(up.cols == 800 && up.rows == 400);
    CHECK(enhance::upscale(img, 1.0).data == img.data);

    CHECK(parse_sharpen("auto") == SharpenMode::Auto);
    bool threw = false;
    try { parse_sharpen("maybe"); } catch (...) { threw = true; }
    CHECK(threw);
}

int main(int argc, char** argv) {
    test_resize();
    test_db_postprocess();
    test_sort_boxes();
    test_ctc();
    test_yaml_dict();
    if (argc > 2) test_yaml_vs_txt(argv[1], argv[2]);
    test_rec_resize();
    test_crop();
    test_orientation();
    test_enhance();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
