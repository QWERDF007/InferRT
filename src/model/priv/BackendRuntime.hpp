#pragma once

#include <inferrt/model/BackendRuntime.hpp>

#include <filesystem>

#ifndef INFERRT_BUILD_ONNX
#define INFERRT_BUILD_ONNX 0
#endif

#ifndef INFERRT_BUILD_OPENVINO
#define INFERRT_BUILD_OPENVINO 0
#endif

namespace irt::model {

/**
 * @brief Replace the process-wide backend factory used by subsequently created models.
 *
 * Passing nullptr restores the production factory.  The hook is intentionally kept in
 * the private model boundary so fault-injection and embedding code can exercise the
 * same transactional path without changing production backend selection.
 */
INFERRT_MODEL_API void SetBackendRuntimeFactoryOverride(
    std::unique_ptr<IBackendRuntime> (*factory)(ModelRuntime::Backend)) noexcept;
}

namespace irt::model::priv {

inline void validateGraphRuntime(const ModelRuntime &runtime, ModelRuntime::Backend backend)
{
    runtime.validate();
    if (runtime.backend() != backend)
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Runtime %s does not match the %s backend",
                             runtime.toString().c_str(), ModelRuntime::backendName(backend));
#if !INFERRT_ENABLE_CUDA
    if (backend == ModelRuntime::Backend::ONNXRuntime && runtime.isGpu())
        throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED, "ONNX Runtime GPU execution requires INFERRT_ENABLE_CUDA");
#endif
}

/**
 * @brief 判断模型配置是否仍为默认主输出设置。
 * @param config 待检查的模型配置。
 * @return 输出名为单元素 ``"output"`` 且未启用 ``featureOnly`` 时返回 true。
 */
inline bool IsDefaultOutputConfig(const IModelConfig &config)
{
    const auto &outputs = config.outputTensorNames();
    return outputs.size() == 1 && outputs.front() == "output" && !config.featureOnly();
}

/**
 * @brief 将已解析的输入 batch 维同步到动态 batch 输出。
 *
 * ONNX Runtime / OpenVINO 的图元数据会把符号 batch 读成 ``-1``。调用方在运行时通过
 * ``setTensorShape`` 解析输入形状后，输出的第 0 维也需要同步，否则自动分配输出缓冲区时
 * 仍会看到未解析维度。
 *
 * @tparam TensorInfoMap value 类型需包含 ``shape`` 与 ``dynamic_batch`` 字段。
 * @param output_info 输出张量元数据表。
 * @param input_shape 已解析的输入张量形状。
 */
template<typename TensorInfoMap>
void PropagateResolvedBatchDimToDynamicOutputs(TensorInfoMap &output_info, const irt::Shape &input_shape)
{
    if (input_shape.empty() || input_shape[0] <= 0)
    {
        return;
    }

    for (auto &entry : output_info)
    {
        auto &info = entry.second;
        if (info.dynamic_batch && !info.shape.empty())
        {
            info.shape[0] = input_shape[0];
        }
    }
}

/** Private capability for backends that compile a standard in-memory ONNX program. */
class INFERRT_MODEL_API OnnxMemoryRuntime : public irt::model::IBackendRuntime
{
public:
    virtual void loadOnnx(const std::shared_ptr<const std::string> &graph, const IModelConfig &config,
                          const std::string &model_name, const std::filesystem::path &cache_dir)
        = 0;
};

/**
 * @brief 创建 ONNX Runtime 后端实例。
 * @return ONNX Runtime 运行时；未启用编译选项时抛出异常。
 */
#if INFERRT_BUILD_ONNX
std::unique_ptr<irt::model::IBackendRuntime> CreateONNXRuntimeBackend();
#endif

/**
 * @brief 创建 OpenVINO 后端实例。
 * @return OpenVINO 运行时；未启用编译选项时抛出异常。
 */
#if INFERRT_BUILD_OPENVINO
std::unique_ptr<irt::model::IBackendRuntime> CreateOpenVINOBackend();
#endif

} // namespace irt::model::priv
