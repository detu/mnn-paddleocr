// SPDX-License-Identifier: Apache-2.0
// Minimal example: OCR one image with PP-OCRv6 (medium) on MNN.
//
//   ./build/ocr_image [image] [models_dir] [backend]
//
// Defaults: examples/sample.png, models/, cpu. Expects the layout produced by
//   scripts/download_models.sh && scripts/convert_to_mnn.sh
// i.e. <models_dir>/PP-OCRv6_medium_{det,rec}/inference.mnn
//
// The orientation classifiers (PP-LCNet_x1_0_doc_ori / _textline_ori) are
// used automatically when their inference.mnn files exist in <models_dir>.
//
// Writes ocr_result.jpg (boxes) and ocr_result.json next to the binary's cwd.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "ppocr/ocr_pipeline.h"

int main(int argc, char** argv) {
    const std::string image_path = argc > 1 ? argv[1] : "examples/sample.png";
    const std::string models = argc > 2 ? argv[2] : "models";
    const std::string backend = argc > 3 ? argv[3] : "cpu";

    const std::string det = models + "/PP-OCRv6_medium_det/inference.mnn";
    const std::string rec = models + "/PP-OCRv6_medium_rec/inference.mnn";
    // The character dictionary lives in the rec model's inference.yml.
    const std::string dict = models + "/PP-OCRv6_medium_rec/inference.yml";
    // Optional orientation classifiers: used when present.
    const std::string doc_ori = models + "/PP-LCNet_x1_0_doc_ori/inference.mnn";
    const std::string line_ori = models + "/PP-LCNet_x1_0_textline_ori/inference.mnn";
    auto exists = [](const std::string& p) { return std::ifstream(p).good(); };

    try {
        // 1. Load the image (8-bit BGR, as PaddleOCR expects).
        cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "cannot read " << image_path << "\n";
            return 1;
        }

        // 2. Choose the runtime and build the det + rec pipeline once.
        ppocr::RuntimeOptions rt;
        rt.backend = ppocr::parse_backend(backend);  // cpu | cuda | vulkan | opencl
        rt.num_threads = 4;

        ppocr::PipelineOptions opts;     // defaults follow the models' inference.yml
        opts.rec_score_thresh = 0.5f;    // drop low-confidence lines
        if (exists(doc_ori)) opts.doc_ori_model = doc_ori;     // fixes 90/180/270 pages
        if (exists(line_ori)) opts.textline_ori_model = line_ori;  // fixes upside-down lines
        // Blurry photos: sharpen only when the blur score is below the threshold.
        opts.enhance.sharpen = ppocr::SharpenMode::Auto;
        opts.enhance.blur_thresh = 100.0;
        // opts.enhance.upscale = 2.0;   // uncomment for small, soft text

        ppocr::OcrPipeline ocr(det, rec, dict, rt, opts);

        // 3. Run OCR. Lines come back in reading order.
        ppocr::Timing t;
        ppocr::RunInfo info;
        std::vector<ppocr::OcrLine> lines = ocr.run(image, &t, &info);

        // 4. Use the results.
        std::cout << "Found " << lines.size() << " text lines in " << image_path;
        if (!opts.doc_ori_model.empty()) std::cout << " (page rotated " << info.doc_angle << " deg)";
        std::cout << ":\n";
        std::cout << "  blur score " << std::fixed << std::setprecision(1) << info.blur_score
                  << (info.blurry ? " -> blurry" : " -> sharp enough")
                  << (info.sharpened ? ", sharpened before OCR" : "") << "\n";
        for (const auto& line : lines) {
            const auto& tl = line.points[0];
            std::cout << "  [" << std::setw(4) << cvRound(tl.x) << "," << std::setw(4)
                      << cvRound(tl.y) << "]  " << std::fixed << std::setprecision(3)
                      << line.rec_score << "  " << line.text << (line.flipped ? "  [flipped]" : "") << "\n";
        }
        std::cout << std::fixed << std::setprecision(1) << "det " << t.det_ms << " ms, rec " << t.rec_ms
                  << " ms, total " << t.total_ms << " ms (" << ppocr::backend_name(rt.backend)
                  << ", first run includes warm-up)\n";

        cv::imwrite("ocr_result.jpg", ppocr::draw_results(image, lines));
        std::ofstream("ocr_result.json") << ppocr::to_json(image_path, lines, info);
        std::cout << "wrote ocr_result.jpg and ocr_result.json\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
