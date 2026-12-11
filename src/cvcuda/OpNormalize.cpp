#include "priv/IOperatorImpl.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/cvcuda/ImagePreprocess.hpp>
#include <inferrt/cvcuda/OpNormalize.h>
#include <inferrt/cvcuda/OpNormalize.hpp>

namespace irt::cvcuda {

IRTStatus normalize(const uint8_t *d_src, float *d_dst, const cv::Size size, const int channels, const float *mean,
                    const float *stddev, cudaStream_t stream)
{
    return normalize({d_src, size.width, size.height, 0}, channels, d_dst, mean, stddev, 1.0F / 255.0F, false, stream);
}

IRTStatus normalize(const uint8_t *d_src, float *d_dst, const cv::Size size, const int channels, const float *mean,
                    const float *stddev, const float scale, cudaStream_t stream)
{
    return normalize({d_src, size.width, size.height, 0}, channels, d_dst, mean, stddev, scale, false, stream);
}

Normalize::Normalize()
    : impl_(std::make_unique<priv::IOperatorImpl>())
{
}

Normalize::~Normalize() = default;

Normalize::Normalize(Normalize &&) noexcept = default;

Normalize &Normalize::operator=(Normalize &&) noexcept = default;

IRTStatus Normalize::operator()(const uint8_t *d_src, float *d_dst, const cv::Size size, const int channels,
                                const float *mean, const float *stddev, cudaStream_t stream)
{
    return (*this)(d_src, d_dst, size, channels, mean, stddev, 1.0F / 255.0F, stream);
}

IRTStatus Normalize::operator()(const uint8_t *d_src, float *d_dst, const cv::Size size, const int channels,
                                const float *mean, const float *stddev, const float scale, cudaStream_t stream)
{
    if (!impl_)
        return ProtectCall([] { throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Cannot invoke moved-from Normalize operator"); });
    return normalize(d_src, d_dst, size, channels, mean, stddev, scale, stream);
}

} // namespace irt::cvcuda
