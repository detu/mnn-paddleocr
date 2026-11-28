// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ppocr/types.h"

namespace MNN {
class Interpreter;
class Session;
class Tensor;
}  // namespace MNN

namespace ppocr {

// Thin wrapper around an MNN Interpreter/Session pair with a single NCHW
// float input and a single float output. The input shape may change between
// calls (dynamic H/W/N); the session is resized only when it does.
class MnnRunner {
public:
    MnnRunner(const std::string& model_path, const RuntimeOptions& opts);
    ~MnnRunner();

    MnnRunner(const MnnRunner&) = delete;
    MnnRunner& operator=(const MnnRunner&) = delete;

    // `input` is contiguous NCHW float data matching `shape` (4 dims).
    // Returns the output tensor in NCHW / row-major order; its shape is
    // written to `out_shape`.
    std::vector<float> run(const std::vector<float>& input,
                           const std::vector<int>& shape,
                           std::vector<int>& out_shape);

    Backend backend() const { return opts_.backend; }

private:
    RuntimeOptions opts_;
    std::shared_ptr<MNN::Interpreter> net_;
    MNN::Session* session_ = nullptr;
    MNN::Tensor* input_ = nullptr;
    std::vector<int> cur_shape_;
};

}  // namespace ppocr
