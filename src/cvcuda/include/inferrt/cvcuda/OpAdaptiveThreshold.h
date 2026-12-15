#pragma once

#include <cuda_runtime.h>
#include <inferrt/core/Status.h>
#include <inferrt/cvcuda/Export.h>
#include <inferrt/cvcuda/ImagePreprocess.hpp>
#include <opencv2/core/types.hpp>

namespace irt::cvcuda {

inline constexpr int ADAPTIVE_THRESH_PERCENTAGE = 1000;

template<typename T>
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus adaptiveThreshold(const T *d_src, T *d_dst, cv::Size size, const int CH,
                                                             const double maxval, const int adaptive_method,
                                                             const int threshold_type, const int block_size,
                                                             const double param, const float *d_weights = nullptr,
                                                             cudaStream_t stream = nullptr);

/** OpenCV Gaussian adaptive threshold using separable weights (e.g. getGaussianKernel, CV_32F).
 * Scratch contains width*height*channels floats. Both images support independent pitches. */
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus adaptiveThresholdGaussian(DeviceImageView source, uint8_t *dst,
                                                                     size_t dst_step, int channels, double maxval,
                                                                     int threshold_type, int window, double delta,
                                                                     const float *device_weights_1d, float *scratch,
                                                                     size_t       scratch_elements,
                                                                     cudaStream_t stream = nullptr);
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus adaptiveThreshold(DeviceImageView source, uint8_t *dst, size_t dst_step,
                                                             int channels, double maxval, int method,
                                                             int threshold_type, int window, double delta,
                                                             const float *device_weights_2d,
                                                             cudaStream_t stream = nullptr);

} // namespace irt::cvcuda
