#pragma once

#include <cuda_runtime.h>
#include <inferrt/core/Status.h>
#include <inferrt/cvcuda/Export.h>
#include <opencv2/core/types.hpp>
#include <opencv2/imgproc.hpp>

namespace irt::cvcuda {

template<typename T>
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus resize(const T *d_src, T *d_dst, cv::Size ssize, cv::Size dsize,
                                                  const int CH, const int interpolation = cv::INTER_LINEAR,
                                                  cudaStream_t stream = nullptr);

/** Write a rectangular window of the resized image into a packed destination. */
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus resizeRegion(const uint8_t *src, uint8_t *dst, cv::Size source_size,
    cv::Size resized_size, cv::Rect window, int channels, int interpolation, cudaStream_t stream);

template<typename T>
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus resize(const T *src, T *dst, cv::Size ssize, cv::Size dsize, int channels,
                                                  int interpolation, size_t src_step_bytes, size_t dst_step_bytes,
                                                  cudaStream_t stream);
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus resizeRegion(const uint8_t *src, uint8_t *dst, cv::Size source_size,
                                                        cv::Size resized_size, cv::Rect window, int channels,
                                                        int interpolation, size_t src_step_bytes, size_t dst_step_bytes,
                                                        cudaStream_t stream);

} // namespace irt::cvcuda
