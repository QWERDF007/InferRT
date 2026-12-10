/**
 * @file BuiltinOperators.hpp
 * @brief 可在代码 DAG 中使用的内置图像流水线算子。
 */

#pragma once

#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/engine/Pipeline.hpp>

namespace irt::engine {

struct INFERRT_ENGINE_API CpuImageToTensorOptions
{
    irt::PreprocessSpec preprocess{};
};

/** 将 submit() 提供的命名 float32 输入复制到 host tensor。 */
struct INFERRT_ENGINE_API CpuCopyTensorOptions
{
    std::string input_name;
};

/** 将 submitTyped()/RequestOptions::typed_inputs 提供的强类型命名输入复制到任意 dtype/Shape 的 host tensor。 */
struct INFERRT_ENGINE_API CpuCopyTypedTensorOptions
{
    std::string input_name;
};

struct INFERRT_ENGINE_API ResizeOptions
{
    irt::PreprocessSpec preprocess{};
    bool crop_to_input{false};
};

struct INFERRT_ENGINE_API CvtColorOptions
{
    irt::PreprocessSpec preprocess{};
};

struct INFERRT_ENGINE_API NormalizeOptions
{
    irt::PreprocessSpec preprocess{};
};

struct INFERRT_ENGINE_API LetterBoxOptions
{
    irt::PreprocessSpec preprocess{};
};

struct INFERRT_ENGINE_API CenterCropOptions
{
    irt::PreprocessSpec preprocess{};
};

/** Built-in image preprocessing pipeline for a model input in host or device memory. */
INFERRT_ENGINE_API std::shared_ptr<const PipelinePlan> makeImagePipeline(const irt::PreprocessSpec &preprocess,
                                                                         MemoryKind model_memory = MemoryKind::DEVICE);

/** @brief 显式注册全部内置 CPU/CUDA 图像算子。 */
INFERRT_ENGINE_API void registerBuiltinOperators(OperatorRegistry &registry);

} // namespace irt::engine
