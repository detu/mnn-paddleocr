// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ppocr/types.h"

namespace ppocr {

class MnnRunner;

struct RecOptions {
    int image_height = 48;   // RecResizeImg image_shape [3, 48, 320]
    int image_width = 320;
    int max_width = 3200;    // upper bound used by PaddleX / TRT dynamic shape
    int batch_size = 6;
};

// Character table for CTC decoding: index 0 is the CTC blank.
class CharDict {
public:
    // Loads either a plain text file (one character per line) or the
    // `PostProcess.character_dict` list straight from the model's
    // inference.yml.
    static CharDict load(const std::string& path);
    static CharDict from_list(std::vector<std::string> chars);

    // Called once the model's class count is known; appends the space
    // character when the model expects it (num_classes == dict + 2).
    void fit_to_model(int num_classes);

    size_t size() const { return chars_.size(); }
    const std::string& at(size_t i) const { return chars_[i]; }

private:
    std::vector<std::string> chars_;  // chars_[0] == "" (blank)
    bool fitted_ = false;
};

namespace rec {

// Parse a YAML `character_dict:` sequence (as written by PaddleX/PyYAML).
std::vector<std::string> parse_yaml_char_dict(const std::string& yaml_text);

// Greedy CTC decode of a [T, C] probability matrix.
RecResult ctc_decode(const float* probs, int T, int C, const CharDict& dict);

// Resize-normalize-pad one crop into `dst` (3 x H x W, CHW).
void resize_norm(const cv::Mat& bgr, int H, int W, float* dst);

}  // namespace rec

class TextRecognizer {
public:
    TextRecognizer(const std::string& model_path, const std::string& dict_path,
                   const RuntimeOptions& rt, const RecOptions& opts = {});
    ~TextRecognizer();

    std::vector<RecResult> recognize(const std::vector<cv::Mat>& crops,
                                     StageTiming* timing = nullptr);

    RecOptions& options() { return opts_; }

private:
    RecOptions opts_;
    CharDict dict_;
    std::unique_ptr<MnnRunner> runner_;
};

}  // namespace ppocr
