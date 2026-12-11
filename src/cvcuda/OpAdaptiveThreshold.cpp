#include "priv/ImageStride.hpp"
#include "priv/OpAdaptiveThresholdImpl.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/cvcuda/OpAdaptiveThreshold.h>
#include <inferrt/cvcuda/OpAdaptiveThreshold.hpp>

#include <cstdint>

namespace irt::cvcuda {

using irt::ProtectCall;

IRTStatus adaptiveThreshold(DeviceImageView src, uint8_t *dst, size_t dst_step, int ch, double high, int method,
                            int type, int window, double delta, const float *weights, cudaStream_t stream)
{
    return ProtectCall(
        [&]
        {
            priv::AdaptiveThresholdImpl<uint8_t> op;
            op(src.data, dst, {src.width, src.height},
               priv::imageStride<uint8_t>(src.width, src.height, ch, src.step_bytes),
               priv::imageStride<uint8_t>(src.width, src.height, ch, dst_step), ch, high, method, type, window, delta,
               weights, stream);
        });
}

template<typename T>
IRTStatus adaptiveThreshold(const T *d_src, T *d_dst, cv::Size size, const int CH, const double maxval,
                            const int adaptive_method, const int threshold_type, const int block_size,
                            const double param, const float *d_weights, cudaStream_t stream)
{
    return adaptiveThreshold({d_src, size.width, size.height, 0}, d_dst, 0, CH, maxval, adaptive_method, threshold_type, block_size, param, d_weights, stream);
}

template INFERRT_CVCUDA_API IRTStatus adaptiveThreshold<uint8_t>(const uint8_t *, uint8_t *, cv::Size, const int,
                                                                 const double, const int, const int, const int,
                                                                 const double, const float *, cudaStream_t);

template<typename T>
AdaptiveThreshold<T>::AdaptiveThreshold()
{
    impl_ = std::make_unique<priv::AdaptiveThresholdImpl<T>>();
}

template<typename T>
AdaptiveThreshold<T>::~AdaptiveThreshold() = default;

template<typename T>
AdaptiveThreshold<T>::AdaptiveThreshold(AdaptiveThreshold &&) noexcept = default;

template<typename T>
AdaptiveThreshold<T> &AdaptiveThreshold<T>::operator=(AdaptiveThreshold &&) noexcept = default;

template<typename T>
IRTStatus AdaptiveThreshold<T>::operator()(const T *d_src, T *d_dst, cv::Size size, const int CH, const double maxval,
                                           const int adaptive_method, const int threshold_type, const int block_size,
                                           const double param, const float *d_weights, cudaStream_t stream)
{
    if (!impl_)
        return ProtectCall([] { throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Cannot invoke moved-from AdaptiveThreshold operator"); });
    return adaptiveThreshold(d_src, d_dst, size, CH, maxval, adaptive_method, threshold_type, block_size, param,
                             d_weights, stream);
}

template class INFERRT_CVCUDA_API AdaptiveThreshold<uint8_t>;

} // namespace irt::cvcuda
