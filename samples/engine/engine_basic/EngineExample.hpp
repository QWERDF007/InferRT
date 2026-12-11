/**
 * @file EngineExample.hpp
 * @brief Engine sample and benchmark 的代码定义模型配置与 DAG。
 *
 * 这里不读取配置文件：示例的模型输入、动态 batch 和预处理图都由 C++ API
 * 显式声明。应用接入时可直接以这些函数中的 PipelineBuilder 调用为起点，按需
 * 重定义自己的不可变 PipelinePlan。
 */

#pragma once

#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/EngineConfig.hpp>
#include <inferrt/engine/Pipeline.hpp>
#include <inferrt/model/Utils.hpp>
#include <inferrt/vision/CpuImagePreprocessor.hpp>

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace irt::sample::engine {

inline bool usesLetterbox(const std::string_view model_name)
{
    return model_name == "yolov8n";
}

/**
 * @brief 与 Engine 内置 CPU 预处理等价的直接路径预处理（BGR→RGB、缩放、/255、归一化）。
 *
 * letterbox 仅用于 YOLO 示例；ImageNet mean/std 用于 resnet18/dinov2/rfdetr。
 */
inline std::vector<float> preprocessForDirect(const irt::engine::EngineConfig &config, const cv::Mat &image)
{
    const auto spec = config.preprocessSpec();
    irt::vision::CpuImagePreprocessor writer(spec);
    std::vector<float>                tensor(
        irt::checkedSizeMul(irt::checkedSizeMul(size_t(spec.input_width), size_t(spec.input_height), "Input pixels"),
                                           size_t(spec.input_channels), "Input elements"));
    writer.write(image, tensor.data(), tensor.size());
    return tensor;
}

inline irt::engine::EngineConfig makeConfig(const std::string_view example, std::filesystem::path engine_file,
                                             const int device_id, const int input_size = 0, const int batch_min = 0,
                                             const int batch_opt = 0, const int batch_max = 0)
{
    irt::engine::EngineConfig config;
    config.engine_file = std::move(engine_file);
    config.device_id   = device_id;

    if (example == "resnet18")
    {
        config.model_name     = "resnet18";
        config.preprocess.input_width    = 224;
        config.preprocess.input_height   = 224;
        config.min_batch_size = 1;
        config.opt_batch_size = 1;
        config.max_batch_size = 1;
        config.max_wait       = std::chrono::microseconds(2000);
        config.execution_slots = 3;
        config.queue_capacity  = 64;
    }
    else if (example == "yolov8n")
    {
        config.model_name     = "yolov8n";
        config.preprocess.input_width    = 640;
        config.preprocess.input_height   = 640;
        config.min_batch_size = 1;
        config.opt_batch_size = 1;
        config.max_batch_size = 1;
        config.max_wait       = std::chrono::microseconds(2000);
        config.execution_slots = 3;
        config.queue_capacity  = 64;
        config.preprocess.mean            = {0.0F, 0.0F, 0.0F};
        config.preprocess.stddev          = {1.0F, 1.0F, 1.0F};
    }
    else if (example == "dinov2_vits14")
    {
        config.model_name          = "dinov2_vits14";
        config.preprocess.input_width         = 518;
        config.preprocess.input_height        = 518;
        config.output_tensor_names = {"x_norm_clstoken"};
        config.feature_tensor_names = {"x_norm_clstoken"};
        config.feature_only         = true;
        config.execution_slots      = 2;
        config.queue_capacity       = 32;
    }
    else if (example == "rfdetr_nano")
    {
        config.model_name          = "rfdetr_nano";
        config.preprocess.input_width         = 1024;
        config.preprocess.input_height        = 1024;
        config.output_tensor_names = {"dets", "labels"};
        config.min_batch_size      = 1;
        config.opt_batch_size      = 1;
        config.max_batch_size      = 1;
        config.max_wait            = std::chrono::microseconds(2000);
        config.execution_slots     = 1;
        config.queue_capacity      = 64;
    }
    else
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Unknown --example: %.*s (expected resnet18, yolov8n, dinov2_vits14, or rfdetr_nano)",
                             static_cast<int>(example.size()), example.data());
    }

    if (input_size > 0)
    {
        config.preprocess.input_width  = input_size;
        config.preprocess.input_height = input_size;
    }
    if (batch_min > 0)
    {
        config.min_batch_size = batch_min;
    }
    if (batch_opt > 0)
    {
        config.opt_batch_size = batch_opt;
    }
    if (batch_max > 0)
    {
        config.max_batch_size = batch_max;
    }

    config.preprocess.padding_mode = usesLetterbox(config.model_name) ? irt::PaddingMode::Letterbox
                                                                      : irt::PaddingMode::DirectResize;
    config.validate();
    return config;
}

/**
 * @brief 构建示例与基准共用的不可变推理流水线计划。
 * @param config 引擎配置（提供目标输入尺寸、色彩格式、填充模式与归一化参数）。
 * @param max_source_size CUDA 预处理预分配的最大源图尺寸；非零时写入动态分辨率上界
 *                        （``max_source_width`` / ``max_source_height``），允许同批混跑不超过该上界的任意分辨率图像；
 *                        传入 ``{0, 0}`` 时，CPU 预处理直接建图，CUDA 预处理回退使用 ``config.preprocess`` 中的源图尺寸或最大源图尺寸。
 * @param cuda_preprocess 为 ``true`` 时构建 CUDA（CVCUDA）预处理链路，否则构建 CPU 预处理链路。
 * @return 编译并冻结后的不可变 ``PipelinePlan``。
 */
inline std::shared_ptr<const irt::engine::PipelinePlan>
makePipeline(const irt::engine::EngineConfig &config, const cv::Size max_source_size, const bool cuda_preprocess)
{
    using namespace irt::engine;

    if ((max_source_size.width == 0) != (max_source_size.height == 0) || max_source_size.width < 0
        || max_source_size.height < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "max_source_size width and height must both be positive or both be zero");
    }

    auto preprocess = config.preprocessSpec();
    preprocess.backend = cuda_preprocess ? irt::PreprocessBackend::CUDA : irt::PreprocessBackend::CPU;
    if (cuda_preprocess && max_source_size.width > 0)
    {
        preprocess.max_source_width = max_source_size.width;
        preprocess.max_source_height = max_source_size.height;
    }
    return makeImagePipeline(preprocess);
}

} // namespace irt::sample::engine
