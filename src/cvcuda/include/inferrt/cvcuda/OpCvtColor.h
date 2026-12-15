#pragma once

#include <cuda_runtime.h>
#include <inferrt/core/Status.h>
#include <inferrt/cvcuda/Export.h>
#include <inferrt/cvcuda/ImagePreprocess.hpp>
#include <opencv2/core/types.hpp>

namespace irt::cvcuda {

template<typename T>
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus cvtColor(const T *d_src, T *d_dst, cv::Size size, const int code,
                                                    cudaStream_t stream = nullptr);

/** Convert a pitched U8 image between the color formats supported by PreprocessSpec. */
[[nodiscard]] INFERRT_CVCUDA_API IRTStatus cvtColor(DeviceImageView src, ColorFormat source_color, uint8_t *dst,
                                                    size_t dst_pitch, ColorFormat destination_color,
                                                    cudaStream_t stream = nullptr);

} // namespace irt::cvcuda
