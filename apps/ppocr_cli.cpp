// SPDX-License-Identifier: Apache-2.0
// Command-line demo: PP-OCRv6 detection + recognition with MNN.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "ppocr/ocr_pipeline.h"

namespace {

void usage(const char* argv0) {
    std::cerr <<
        "Usage: " << argv0 << " --det DET.mnn --rec REC.mnn --dict DICT(.txt|inference.yml) "
        "--image IMG [options]\n\n"
        "Runtime:\n"
        "  --backend cpu|cuda|vulkan|opencl   (default cpu)\n"
        "  --precision normal|high|low        (default normal; low = fp16 on GPU)\n"
        "  --threads N                        CPU threads (default 4)\n"
        "  --cache FILE                       GPU tuning cache file\n"
        "Detection:\n"
        "  --limit-type min|max  --limit-side N  --max-side N   (default min / 64 / 4000)\n"
        "  --det-thresh F  --box-thresh F  --unclip F           (default 0.2 / 0.45 / 1.4)\n"
        "Orientation (optional, PaddleOCR 3.x pipeline):\n"
        "  --doc-ori DOC_ORI.mnn          whole-image 0/90/180/270 correction\n"
        "  --textline-ori LINE_ORI.mnn    per-line 0/180 correction\n"
        "  --textline-thresh F            min P(180) to flip a line (default 0.0)\n"
        "Blurry / small text (optional):\n"
        "  --sharpen off|on|auto          unsharp mask; auto = only if the image is blurry (default off)\n"
        "  --sharpen-amount F  --sharpen-sigma F   (default 1.0 / 1.0)\n"
        "  --upscale F                    enlarge before detection, e.g. 2 (default 1 = off)\n"
        "  --blur-thresh F                blur score below this counts as blurry (default 100)\n"
        "Recognition:\n"
        "  --rec-batch N        (default 6; use 1 on GPU to avoid frequent re-allocations)\n"
        "  --rec-thresh F       drop lines below this score (default 0.0)\n"
        "Output:\n"
        "  --json FILE  --vis FILE  --repeat N (benchmark)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "-h" || k == "--help") { usage(argv[0]); return 0; }
        if (k.rfind("--", 0) != 0 || i + 1 >= argc) { usage(argv[0]); return 1; }
        a[k.substr(2)] = argv[++i];
    }
    for (const char* req : {"det", "rec", "dict", "image"}) {
        if (!a.count(req)) { usage(argv[0]); return 1; }
    }
    auto get = [&](const std::string& k, const std::string& def) {
        auto it = a.find(k);
        return it == a.end() ? def : it->second;
    };

    try {
        ppocr::RuntimeOptions rt;
        rt.backend = ppocr::parse_backend(get("backend", "cpu"));
        rt.precision = ppocr::parse_precision(get("precision", "normal"));
        rt.num_threads = std::stoi(get("threads", "4"));
        rt.cache_file = get("cache", "");

        ppocr::PipelineOptions po;
        po.det.limit_type = get("limit-type", po.det.limit_type);
        po.det.limit_side_len = std::stoi(get("limit-side", std::to_string(po.det.limit_side_len)));
        po.det.max_side_limit = std::stoi(get("max-side", std::to_string(po.det.max_side_limit)));
        po.det.thresh = std::stof(get("det-thresh", std::to_string(po.det.thresh)));
        po.det.box_thresh = std::stof(get("box-thresh", std::to_string(po.det.box_thresh)));
        po.det.unclip_ratio = std::stof(get("unclip", std::to_string(po.det.unclip_ratio)));
        po.rec.batch_size = std::stoi(get("rec-batch", std::to_string(po.rec.batch_size)));
        po.rec_score_thresh = std::stof(get("rec-thresh", std::to_string(po.rec_score_thresh)));
        po.doc_ori_model = get("doc-ori", "");
        po.textline_ori_model = get("textline-ori", "");
        po.textline_ori_thresh = std::stof(get("textline-thresh", "0.0"));
        po.enhance.sharpen = ppocr::parse_sharpen(get("sharpen", "off"));
        po.enhance.sharpen_amount = std::stod(get("sharpen-amount", "1.0"));
        po.enhance.sharpen_sigma = std::stod(get("sharpen-sigma", "1.0"));
        po.enhance.upscale = std::stod(get("upscale", "1.0"));
        po.enhance.blur_thresh = std::stod(get("blur-thresh", "100"));
        const int repeat = std::max(1, std::stoi(get("repeat", "1")));

        cv::Mat img = cv::imread(a["image"], cv::IMREAD_COLOR);
        if (img.empty()) { std::cerr << "cannot read image " << a["image"] << "\n"; return 1; }

        ppocr::OcrPipeline ocr(a["det"], a["rec"], a["dict"], rt, po);
        std::cerr << "backend: " << ppocr::backend_name(rt.backend) << "\n";

        std::vector<ppocr::OcrLine> lines;
        ppocr::Timing t, sum;
        ppocr::RunInfo info;
        for (int r = 0; r < repeat; ++r) {
            lines = ocr.run(img, &t, &info);
            if (r > 0 || repeat == 1) {
                sum.doc_ori_ms += t.doc_ori_ms; sum.enhance_ms += t.enhance_ms;
                sum.det_ms += t.det_ms;
                sum.crop_ms += t.crop_ms; sum.textline_ori_ms += t.textline_ori_ms;
                sum.rec_ms += t.rec_ms; sum.total_ms += t.total_ms;
            }
        }
        const int n = repeat > 1 ? repeat - 1 : 1;  // first run is warm-up

        if (!po.doc_ori_model.empty()) std::cerr << "document angle: " << info.doc_angle << "\n";
        std::cerr << "blur score: " << info.blur_score << (info.blurry ? " (BLURRY" : " (ok")
                  << ", threshold " << po.enhance.blur_thresh << ")"
                  << (info.sharpened ? ", sharpened" : "");
        if (info.upscale > 1.0) std::cerr << ", upscaled x" << info.upscale;
        std::cerr << "\n";
        if (info.blurry && !info.sharpened)
            std::cerr << "warning: image looks blurry; try --sharpen auto and/or --upscale 2, "
                         "or lower --det-thresh / --box-thresh\n";
        for (size_t i = 0; i < lines.size(); ++i)
            std::cout << i << "\t" << lines[i].rec_score << "\t" << lines[i].text
                      << (lines[i].flipped ? "\t(flipped)" : "") << "\n";
        std::cerr << "lines: " << lines.size() << "  doc_ori " << sum.doc_ori_ms / n
                  << " ms, enhance " << sum.enhance_ms / n << " ms, det " << sum.det_ms / n << " ms, textline_ori "
                  << sum.textline_ori_ms / n << " ms, crop "
                  << sum.crop_ms / n << " ms, rec " << sum.rec_ms / n << " ms, total "
                  << sum.total_ms / n << " ms\n";

        if (a.count("json")) {
            std::ofstream(a["json"]) << ppocr::to_json(a["image"], lines, info);
        }
        if (a.count("vis")) {
            cv::imwrite(a["vis"], ppocr::draw_results(img, lines));
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
