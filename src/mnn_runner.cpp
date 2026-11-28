// SPDX-License-Identifier: Apache-2.0
#include "ppocr/mnn_runner.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>
#include <MNN/Tensor.hpp>

namespace ppocr {

Backend parse_backend(const std::string& n) {
    std::string s = n;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "cpu") return Backend::CPU;
    if (s == "cuda") return Backend::CUDA;
    if (s == "vulkan") return Backend::Vulkan;
    if (s == "opencl") return Backend::OpenCL;
    throw std::invalid_argument("unknown backend: " + n + " (cpu|cuda|vulkan|opencl)");
}

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::CPU: return "cpu";
        case Backend::CUDA: return "cuda";
        case Backend::Vulkan: return "vulkan";
        case Backend::OpenCL: return "opencl";
    }
    return "?";
}

Precision parse_precision(const std::string& n) {
    if (n == "normal") return Precision::Normal;
    if (n == "high") return Precision::High;
    if (n == "low") return Precision::Low;
    throw std::invalid_argument("unknown precision: " + n + " (normal|high|low)");
}

static MNNForwardType to_mnn(Backend b) {
    switch (b) {
        case Backend::CPU: return MNN_FORWARD_CPU;
        case Backend::CUDA: return MNN_FORWARD_CUDA;
        case Backend::Vulkan: return MNN_FORWARD_VULKAN;
        case Backend::OpenCL: return MNN_FORWARD_OPENCL;
    }
    return MNN_FORWARD_CPU;
}

MnnRunner::MnnRunner(const std::string& model_path, const RuntimeOptions& opts)
    : opts_(opts) {
    net_.reset(MNN::Interpreter::createFromFile(model_path.c_str()),
               MNN::Interpreter::destroy);
    if (!net_) throw std::runtime_error("failed to load MNN model: " + model_path);

    if (!opts.cache_file.empty() && opts.backend != Backend::CPU)
        net_->setCacheFile(opts.cache_file.c_str());

    MNN::ScheduleConfig cfg;
    cfg.type = to_mnn(opts.backend);
    cfg.backupType = MNN_FORWARD_CPU;
    if (opts.backend == Backend::CPU) {
        cfg.numThread = std::max(1, opts.num_threads);
    } else {
        // For GPU backends numThread carries tuning/memory mode flags.
        cfg.mode = MNN_GPU_TUNING_WIDE | MNN_GPU_MEMORY_BUFFER;
    }

    MNN::BackendConfig bk;
    switch (opts.precision) {
        case Precision::Normal: bk.precision = MNN::BackendConfig::Precision_Normal; break;
        case Precision::High: bk.precision = MNN::BackendConfig::Precision_High; break;
        case Precision::Low: bk.precision = MNN::BackendConfig::Precision_Low; break;
    }
    cfg.backendConfig = &bk;

    session_ = net_->createSession(cfg);
    if (!session_) throw std::runtime_error("failed to create MNN session for " + model_path);
    input_ = net_->getSessionInput(session_, nullptr);


    if (!opts.cache_file.empty() && opts.backend != Backend::CPU)
        net_->updateCacheFile(session_);
}

MnnRunner::~MnnRunner() {
    if (net_ && session_) net_->releaseSession(session_);
}

std::vector<float> MnnRunner::run(const std::vector<float>& input,
                                  const std::vector<int>& shape,
                                  std::vector<int>& out_shape) {
    if (shape.size() != 4) throw std::invalid_argument("expected NCHW shape");
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    if (n != input.size()) throw std::invalid_argument("input size mismatch");

    if (shape != cur_shape_) {
        net_->resizeTensor(input_, shape);
        net_->resizeSession(session_);
        cur_shape_ = shape;
    }

    MNN::Tensor host(input_, MNN::Tensor::CAFFE);
    std::memcpy(host.host<float>(), input.data(), n * sizeof(float));
    input_->copyFromHostTensor(&host);

    if (net_->runSession(session_) != MNN::NO_ERROR)
        throw std::runtime_error("MNN runSession failed");

    MNN::Tensor* out = net_->getSessionOutput(session_, nullptr);
    MNN::Tensor out_host(out, MNN::Tensor::CAFFE);
    out->copyToHostTensor(&out_host);

    out_shape = out_host.shape();
    size_t m = static_cast<size_t>(out_host.elementSize());
    const float* p = out_host.host<float>();
    return std::vector<float>(p, p + m);
}

}  // namespace ppocr
