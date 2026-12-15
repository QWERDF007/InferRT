#pragma once

#include <cuda_runtime.h>
#include <inferrt/core/Status.h>
#include <inferrt/cvcuda/Export.h>
#include <opencv2/core/types.hpp>

namespace irt::cvcuda {

template<typename T, typename CT>
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus integral(const T *d_src, CT *d_dst, cv::Size ssize, const int CH,
                                                    cudaStream_t stream = nullptr);

template<class T, class CT>
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus integral(const T *src, CT *dst, cv::Size size, int ch,
                                                    size_t source_step_bytes, cudaStream_t stream);
} // namespace irt::cvcuda
