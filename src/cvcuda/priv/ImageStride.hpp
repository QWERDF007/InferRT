#pragma once
#include <inferrt/core/Exception.hpp>

#include <climits>
#include <cstdint>

namespace irt::cvcuda::priv {
// Some legacy CUDA kernels address rows in signed element offsets. Check once before narrowing.
template<class T>
int imageStride(int width, int height, int channels, size_t bytes)
{
    if (width <= 0 || height <= 0 || channels <= 0 || channels > 4)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid interleaved image extent");
    const size_t packed = size_t(width) * channels;
    const size_t pitch  = bytes ? bytes / sizeof(T) : packed;
    if (bytes % sizeof(T) || pitch < packed || pitch > size_t(INT_MAX) / height)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid image row stride");
    return int(pitch);
}
} // namespace irt::cvcuda::priv
