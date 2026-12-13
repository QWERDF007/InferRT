#pragma once

#include <ImagePlan.hpp>
#include <ImageTaskSource.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/IModel.hpp>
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
};

// Synchronous BGR image tasks share input validation, storage, transfers and execution.
class ImageSession
{
public:
    using Prepare = std::function<PreprocessSpec(cv::Size, std::span<const TensorInfo>)>;
    ImageSession(const std::string &path, const ImageSessionConfig &config, const Prepare &prepare);
    ~ImageSession();
    internal::ImageTaskSource source() const;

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
        TensorInfo   info;
        HostBuffer   host;
        DeviceBuffer device;

        bool onDevice() const
        {
            return info.desc.memory_kind == MemoryKind::DEVICE;
        }

        BufferView bind(IModel &model, size_t batch);
    };

    std::mutex mutex_;
    int        device_{-1};
    cv::Size   size_;
    std::shared_ptr<internal::ImagePlan>          plan_;
    ModelRuntime                                  runtime_;
    std::unique_ptr<vision::CpuImagePreprocessor> writer_;
    Port                                          input_;
    std::vector<Port>                             outputs_;
};
} // namespace irt::model::priv
