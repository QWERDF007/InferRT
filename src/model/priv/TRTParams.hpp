#pragma once

#include "TRTLogging.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>

namespace irt::model {

/**
 * @brief CUDA stream 智能指针使用的具名删除器。
 *
 * 删除器负责销毁 cudaStream_t 并释放承载 stream 句柄的指针对象。
 */
struct StreamDeleter
{
    void operator()(cudaStream_t *stream) const noexcept
    {
        if (stream)
        {
            if (*stream != nullptr)
            {
                static_cast<void>(cudaStreamDestroy(*stream));
            }
            delete stream;
        }
    }
};

/**
 * @brief 创建一个非阻塞 CUDA stream。
 * @return 成功时返回持有 stream 的智能指针，失败时返回空指针。
 */
inline std::unique_ptr<cudaStream_t, StreamDeleter> MakeCudaStream()
{
    std::unique_ptr<cudaStream_t, StreamDeleter> stream(new cudaStream_t{nullptr});
    if (cudaStreamCreateWithFlags(stream.get(), cudaStreamNonBlocking) != cudaSuccess)
    {
        stream.reset(nullptr);
    }

    return stream;
}

/**
 * @brief TensorRT 运行时对象集合。
 */
typedef struct TensorRTParams
{
    /// 已构建或已加载的 TensorRT engine。
    std::shared_ptr<nvinfer1::ICudaEngine> engine{nullptr};

    /// 与 engine 绑定的执行上下文。
    std::unique_ptr<nvinfer1::IExecutionContext> context{nullptr};

    /// 推理阶段使用的 CUDA stream。
    std::unique_ptr<cudaStream_t, StreamDeleter> stream{nullptr};

    /// 调用方显式指定的外部 CUDA stream；为空时回退到内部 stream。
    cudaStream_t external_stream{nullptr};

    /// TensorRT 日志对象。
    std::shared_ptr<TRTLogger> logger{nullptr};

    /// 当前日志级别。
    nvinfer1::ILogger::Severity log_level{nvinfer1::ILogger::Severity::kWARNING};

    /// 当前 engine 是否为仅特征提取的裁剪网络。
    bool feature_only{false};
} TRTParams;

} // namespace irt::model
