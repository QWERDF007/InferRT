#pragma once
#include <cuda_runtime_api.h>
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/Export.h>
#include <opencv2/core.hpp>

#include <memory>
#include <span>

namespace irt::vision {
class CpuImagePreprocessor;
}

namespace irt::model {
/** Serial staging for decoded U8 images on one device/stream. Call from the selected device. */
class INFERRT_MODEL_API ImagePreprocessor
{
public:
    ImagePreprocessor();
    ~ImagePreprocessor();
    ImagePreprocessor(const ImagePreprocessor &)            = delete;
    ImagePreprocessor &operator=(const ImagePreprocessor &) = delete;
    /** Invalid inputs preserve the prior frame; a failed transfer requires another successful upload. */
    void               upload(const cv::Mat &image, cudaStream_t stream);
    /** Source must be page-locked and remain unchanged until its stream has consumed the upload. */
    void               uploadPinned(const cv::Mat &image, cudaStream_t stream);
    const float       *uploadMask(std::span<const float> mask);
    /** Drain prior work before replacing or destroying the owning stream. */
    void               reset() noexcept;
    void               render(const PreprocessSpec &spec, float *dst, size_t elements);
    void renderView(cv::Rect roi, cv::Rect content, const PreprocessSpec &spec, const float *device_mask, float keep,
                    float *dst, size_t elements);
    /** Return an owned host tensor, including exactly one D2H if CUDA was requested. */
    std::vector<float> toHost(const cv::Mat &image, const PreprocessSpec &spec, int device = 0);

    [[nodiscard]] size_t storageAllocations() const noexcept
    {
        return allocations_;
    }

private:
    std::unique_ptr<vision::CpuImagePreprocessor> cpu_;
    size_t                                        allocations_{};

    template<typename Buffer>
    void reserve(Buffer &buffer, size_t elements, TensorDataType type)
    {
        const bool allocate = elements && (buffer.dataType() != type || buffer.capacity() < elements);
        buffer.resize(elements, type);
        allocations_ += allocate;
    }

    void             uploadImage(const cv::Mat &image, cudaStream_t stream, bool pinned);
    DeviceBuffer     source_, work_, result_, mask_;
    PinnedHostBuffer staging_, mask_staging_;
    cudaEvent_t      uploaded_{}, mask_uploaded_{};
    cudaStream_t     stream_{};
    int              width_{}, height_{}, channels_{}, device_{-1};
};
} // namespace irt::model
