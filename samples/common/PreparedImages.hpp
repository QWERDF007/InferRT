#pragma once
#include <inferrt/model/ImagePreprocessor.hpp>
#include <inferrt/model/Utils.hpp>
#include <inferrt/vision/CpuImagePreprocessor.hpp>

namespace irt::samples {
inline PreprocessSpec imageNetSpec(const Shape &shape)
{
    if (shape.rank() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected Nx3xHxW image input");
    PreprocessSpec spec;
    spec.input_width  = int(shape[3]);
    spec.input_height = int(shape[2]);
    return spec;
}

// Own the model input at its consumption boundary. A host snapshot is only taken for an explicit dump.
class PreparedImages
{
public:
    PreparedImages(const std::vector<cv::Mat> &images, PreprocessSpec spec, PreprocessBackend backend,
                   bool device_input, cudaStream_t stream)
        : stream_(stream)
        , device_input_(device_input)
    {
        spec.backend = backend;
        spec.validate();
        size_t elements
            = checkedSizeMul(size_t(spec.input_width) * spec.input_height, size_t(spec.input_channels), "Image tensor");
        count_ = checkedSizeMul(images.size(), elements, "Batch tensor");
        if (device_input_ || backend == PreprocessBackend::CUDA)
            device_.resize(count_);
        if (backend == PreprocessBackend::CUDA)
        {
            for (size_t i = 0; i < images.size(); ++i)
            {
                stage_.upload(images[i], stream);
                stage_.render(spec, static_cast<float *>(device_.data()) + i * elements, elements);
            }
            if (!device_input_)
            {
                host_.resize(count_);
                model::checkCuda(
                    cudaMemcpyAsync(host_.data(), device_.data(), sizeBytes(), cudaMemcpyDeviceToHost, stream),
                    "Download prepared batch");
            }
            model::checkCuda(cudaStreamSynchronize(stream), "Complete preprocessing");
        }
        else
        {
            host_.resize(count_);
            vision::CpuImagePreprocessor writer(spec);
            for (size_t i = 0; i < images.size(); ++i) writer.write(images[i], host_.data() + i * elements, elements);
            upload_ = device_input_;
        }
    }

    size_t sizeBytes() const
    {
        return count_ * sizeof(float);
    }

    BufferView binding(const std::string &name)
    {
        return BufferView::fromBytes(device_input_ ? device_.data() : host_.data(), sizeBytes(),
                                     device_input_ ? MemoryKind::DEVICE : MemoryKind::HOST, name);
    }

    void transfer()
    {
        if (upload_)
        {
            model::checkCuda(
                cudaMemcpyAsync(device_.data(), host_.data(), sizeBytes(), cudaMemcpyHostToDevice, stream_),
                "Upload prepared batch");
            model::checkCuda(cudaStreamSynchronize(stream_), "Complete input upload");
        }
    }

    const float *hostSnapshot()
    {
        if (host_.empty() && count_)
        {
            host_.resize(count_);
            model::checkCuda(
                cudaMemcpyAsync(host_.data(), device_.data(), sizeBytes(), cudaMemcpyDeviceToHost, stream_),
                "Snapshot model input");
            model::checkCuda(cudaStreamSynchronize(stream_), "Complete input snapshot");
        }
        return host_.data();
    }

private:
    model::DeviceBuffer      device_;
    std::vector<float>       host_;
    cudaStream_t             stream_;
    size_t                   count_{};
    bool                     device_input_, upload_{};
    model::ImagePreprocessor stage_;
};
} // namespace irt::samples
