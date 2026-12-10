#pragma once

#include "IOperatorImpl.hpp"

#include <cuda_runtime.h>

namespace irt::cvcuda::priv {

struct ResizeWindow
{
    int width, height; // Stored output extent
    int left, top;     // Origin in the full resized image
    int full_width, full_height;
};

template<typename T>
class ResizeImpl final : public IOperatorImpl
{
public:
    explicit ResizeImpl()  = default;
    ~ResizeImpl() override = default;

    void operator()(const T *d_src, T *d_dst, const int2 ssize, const int sstride, const int2 dsize, const int dstride,
                    const int CH, const int interpolation, cudaStream_t stream);

    static void RunResize(const T *d_src, T *d_dst, const int2 ssize, const int sstride, ResizeWindow dsize, const int dstride,
                   const int CH, const int interpolation, cudaStream_t stream);
};

} // namespace irt::cvcuda::priv