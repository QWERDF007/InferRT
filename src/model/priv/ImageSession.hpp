#pragma once

#include <ImagePlan.hpp>
#include <inferrt/model/IModelConfig.hpp>
#include <optional>
#include <ImageTaskSource.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/Buffers.hpp>
#endif
#include <inferrt/vision/CpuImagePreprocessor.hpp>

#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace irt::model::priv {

struct ImageSessionConfig
{
    std::string runtime;
    std::string model;
    int         max_batch;
    cv::Size    input_size;
    int         classes;
    std::optional<ModelPrecision> precision;
    bool strict_precision;
};

// Synchronous BGR image tasks share input validation, storage, transfers and execution.
class ImageSession
{
public:
    using Prepare = std::function<PreprocessSpec(cv::Size, std::span<const TensorInfo>)>;
    ImageSession(const std::string &path, const ImageSessionConfig &config, const Prepare &prepare);
    ~ImageSession();
    internal::ImageTaskSource source() const;

    const ExecutionSummary &executionSummary() const noexcept
    {
        return summary_;
    }

    std::string explain() const
    {
        return formatExecutionSummary(summary_, {}, summary_.input_memory == "device" ? "host->device" : "host", "cache");
    }

    cv::Size inputSize() const
    {
        return size_;
    }

    struct Output
    {
        const TensorInfo      &info;
        std::span<const float> values;
    };

    // The lock keeps the borrowed output buffers stable until the task finishes decoding.
    struct Batch
    {
        std::unique_lock<std::mutex> lock;
        std::vector<Output>          outputs;
    };

    [[nodiscard]] Batch run(std::span<const cv::Mat> images);

private:
    struct Port
    {
        TensorInfo         info;
        std::vector<float> host;
#if INFERRT_BUILD_TENSORRT
        DeviceBuffer device;
        DeviceBuffer device_f16{TensorDataType::F16};
#endif

        bool onDevice() const
        {
            return info.desc.memory_kind == MemoryKind::DEVICE;
        }

        BufferView bind(internal::ImagePlan::Program &model, size_t batch);
    };

    std::mutex                                    mutex_;
    int                                           device_{-1};
    int                                           channels_{3};
    cv::Size                                      size_;
    std::shared_ptr<internal::ImagePlan>          plan_;
    ModelRuntime                                  runtime_;
    std::unique_ptr<vision::CpuImagePreprocessor> writer_;
    Port                                          input_;
    std::vector<Port>                             outputs_;
    ExecutionSummary                              summary_;
};
} // namespace irt::model::priv
