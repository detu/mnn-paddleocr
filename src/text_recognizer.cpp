// SPDX-License-Identifier: Apache-2.0
// PP-OCRv6 text recognition (CTC head) — RecResizeImg + CTCLabelDecode.
#include "ppocr/text_recognizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "ppocr/mnn_runner.h"

namespace ppocr {
namespace {

void append_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | (cp >> 18));
        s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// YAML double-quoted scalar body (without the quotes).
std::string unescape_double(const std::string& in) {
    std::string out;
    for (size_t i = 0; i < in.size(); ++i) {
        char c = in[i];
        if (c != '\\' || i + 1 >= in.size()) { out += c; continue; }
        char e = in[++i];
        auto hex = [&](int n) {
            if (i + n >= in.size()) throw std::runtime_error("bad YAML escape");
            uint32_t cp = static_cast<uint32_t>(std::stoul(in.substr(i + 1, n), nullptr, 16));
            i += n;
            append_utf8(out, cp);
        };
        switch (e) {
            case '0': out += '\0'; break;
            case 'a': out += '\a'; break;
            case 'b': out += '\b'; break;
            case 't': case '\t': out += '\t'; break;
            case 'n': out += '\n'; break;
            case 'v': out += '\v'; break;
            case 'f': out += '\f'; break;
            case 'r': out += '\r'; break;
            case 'e': out += '\x1b'; break;
            case ' ': out += ' '; break;
            case '"': out += '"'; break;
            case '/': out += '/'; break;
            case '\\': out += '\\'; break;
            case 'N': append_utf8(out, 0x85); break;
            case '_': append_utf8(out, 0xA0); break;
            case 'L': append_utf8(out, 0x2028); break;
            case 'P': append_utf8(out, 0x2029); break;
            case 'x': hex(2); break;
            case 'u': hex(4); break;
            case 'U': hex(8); break;
            default: out += '\\'; out += e; break;
        }
    }
    return out;
}

std::string rstrip_cr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

}  // namespace

namespace rec {

std::vector<std::string> parse_yaml_char_dict(const std::string& text) {
    std::istringstream ss(text);
    std::string line;
    std::vector<std::string> chars;
    bool in_list = false;
    size_t key_indent = 0;
    while (std::getline(ss, line)) {
        line = rstrip_cr(line);
        size_t ind = line.find_first_not_of(' ');
        if (!in_list) {
            if (ind == std::string::npos) continue;
            const std::string key = "character_dict:";
            if (line.compare(ind, key.size(), key) == 0) {
                std::string rest = line.substr(ind + key.size());
                if (rest.find_first_not_of(' ') != std::string::npos)
                    throw std::runtime_error(
                        "inline character_dict lists are not supported; "
                        "use scripts/export_dict.py to produce a .txt dictionary");
                in_list = true;
                key_indent = ind;
            }
            continue;
        }
        if (ind == std::string::npos) continue;  // blank line
        if (ind < key_indent || line[ind] != '-') break;
        if (line.size() > ind + 1 && line[ind + 1] != ' ') break;
        std::string v = line.size() > ind + 2 ? line.substr(ind + 2) : std::string();
        if (v.size() >= 2 && v.front() == '\'' && v.back() == '\'') {
            std::string body = v.substr(1, v.size() - 2), out;
            for (size_t i = 0; i < body.size(); ++i) {
                out += body[i];
                if (body[i] == '\'' && i + 1 < body.size() && body[i + 1] == '\'') ++i;
            }
            chars.push_back(out);
        } else if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
            chars.push_back(unescape_double(v.substr(1, v.size() - 2)));
        } else {
            // Plain scalar; trailing spaces are not significant in YAML.
            while (!v.empty() && v.back() == ' ') v.pop_back();
            chars.push_back(v);
        }
    }
    if (!in_list) throw std::runtime_error("no 'character_dict:' list found in YAML");
    return chars;
}

RecResult ctc_decode(const float* probs, int T, int C, const CharDict& dict) {
    RecResult r;
    int prev = -1;
    double sum = 0.0;
    int count = 0;
    for (int t = 0; t < T; ++t) {
        const float* row = probs + static_cast<size_t>(t) * C;
        int idx = static_cast<int>(std::max_element(row, row + C) - row);
        if (idx != 0 && idx != prev) {
            if (static_cast<size_t>(idx) < dict.size()) r.text += dict.at(idx);
            sum += row[idx];
            ++count;
        }
        prev = idx;
    }
    r.score = count ? static_cast<float>(sum / count) : 0.f;
    return r;
}

void resize_norm(const cv::Mat& bgr, int H, int W, float* dst) {
    const double ratio = static_cast<double>(bgr.cols) / std::max(1, bgr.rows);
    int rw = static_cast<int>(std::ceil(H * ratio));
    rw = std::clamp(rw, 1, W);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(rw, H));
    std::fill(dst, dst + static_cast<size_t>(3) * H * W, 0.f);
    for (int y = 0; y < H; ++y) {
        const uchar* row = resized.ptr<uchar>(y);
        for (int x = 0; x < rw; ++x)
            for (int c = 0; c < 3; ++c)
                dst[(static_cast<size_t>(c) * H + y) * W + x] = (row[x * 3 + c] / 255.f - 0.5f) / 0.5f;
    }
}

}  // namespace rec

CharDict CharDict::from_list(std::vector<std::string> chars) {
    CharDict d;
    d.chars_.reserve(chars.size() + 2);
    d.chars_.emplace_back();  // CTC blank
    for (auto& c : chars) d.chars_.push_back(std::move(c));
    return d;
}

CharDict CharDict::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open dictionary: " + path);
    std::stringstream buf;
    buf << f.rdbuf();
    const std::string text = buf.str();

    if (ends_with(path, ".yml") || ends_with(path, ".yaml"))
        return from_list(rec::parse_yaml_char_dict(text));

    std::vector<std::string> chars;
    std::istringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) chars.push_back(rstrip_cr(line));
    while (!chars.empty() && chars.back().empty()) chars.pop_back();  // trailing newline(s)
    return from_list(std::move(chars));
}

void CharDict::fit_to_model(int num_classes) {
    if (fitted_) return;
    const int n = static_cast<int>(chars_.size());  // blank + dict
    if (num_classes == n + 1) {
        chars_.emplace_back(" ");  // use_space_char=True
    } else if (num_classes != n) {
        throw std::runtime_error("dictionary size (" + std::to_string(n - 1) +
                                 ") does not match model classes (" +
                                 std::to_string(num_classes) + ")");
    }
    fitted_ = true;
}

TextRecognizer::TextRecognizer(const std::string& model_path, const std::string& dict_path,
                               const RuntimeOptions& rt, const RecOptions& opts)
    : opts_(opts),
      dict_(CharDict::load(dict_path)),
      runner_(std::make_unique<MnnRunner>(model_path, rt)) {}

TextRecognizer::~TextRecognizer() = default;

std::vector<RecResult> TextRecognizer::recognize(const std::vector<cv::Mat>& crops,
                                                 StageTiming* timing) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    StageTiming st;
    if (timing) *timing = st;
    const int n = static_cast<int>(crops.size());
    std::vector<RecResult> results(n);
    if (n == 0) return results;

    // Sort by aspect ratio so each batch pads to a similar width.
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::vector<float> ratios(n);
    for (int i = 0; i < n; ++i)
        ratios[i] = static_cast<float>(crops[i].cols) / std::max(1, crops[i].rows);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ratios[a] < ratios[b]; });

    const int H = opts_.image_height;
    const int bs = std::max(1, opts_.batch_size);
    for (int beg = 0; beg < n; beg += bs) {
        const int end = std::min(n, beg + bs);
        float max_ratio = static_cast<float>(opts_.image_width) / H;
        for (int i = beg; i < end; ++i) max_ratio = std::max(max_ratio, ratios[order[i]]);
        int W = static_cast<int>(H * max_ratio);
        W = std::min(W, opts_.max_width);

        auto tp0 = clk::now();
        const int b = end - beg;
        const size_t per = static_cast<size_t>(3) * H * W;
        std::vector<float> input(per * b);
        for (int i = 0; i < b; ++i) rec::resize_norm(crops[order[beg + i]], H, W, input.data() + per * i);

        auto tp1 = clk::now();
        std::vector<int> oshape;
        std::vector<float> out = runner_->run(input, {b, 3, H, W}, oshape);
        auto tp2 = clk::now();
        // Expected [N, T, C]; tolerate a leading singleton dim.
        while (oshape.size() > 3 && oshape[0] == 1) oshape.erase(oshape.begin());
        if (oshape.size() != 3 || oshape[0] != b)
            throw std::runtime_error("unexpected rec output shape");
        const int T = oshape[1], C = oshape[2];
        dict_.fit_to_model(C);

        for (int i = 0; i < b; ++i) {
            float* p = out.data() + static_cast<size_t>(i) * T * C;
            // Exported heads normally include softmax; apply it if not.
            float s = 0.f;
            for (int c = 0; c < C; ++c) s += p[c];
            if (std::fabs(s - 1.f) > 1e-2f) {
                for (int t = 0; t < T; ++t) {
                    float* r = p + static_cast<size_t>(t) * C;
                    float m = *std::max_element(r, r + C), z = 0.f;
                    for (int c = 0; c < C; ++c) z += (r[c] = std::exp(r[c] - m));
                    for (int c = 0; c < C; ++c) r[c] /= z;
                }
            }
            results[order[beg + i]] = rec::ctc_decode(p, T, C, dict_);
        }
        auto tp3 = clk::now();
        st.pre_ms += ms(tp0, tp1);
        st.infer_ms += ms(tp1, tp2);
        st.post_ms += ms(tp2, tp3);
    }
    if (timing) *timing = st;
    return results;
}

}  // namespace ppocr
