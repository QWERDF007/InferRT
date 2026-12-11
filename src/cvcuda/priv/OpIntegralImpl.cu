#include "OpIntegralImpl.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>
#include <inferrt/util/CudaCheckError.hpp>

#include <cub/block/block_scan.cuh>

#include <cstdint>
#include <type_traits>

namespace irt::cvcuda::priv {

// One CTA scans each row/channel, carrying the last prefix between tiles.
template<typename T, typename CT, int CH>
__global__ void scanRow(const T *src, CT *dst, int width, int stride, int dst_w)
{
    using Acc  = std::conditional_t<std::is_floating_point_v<T>, double, uint32_t>;
    using Scan = cub::BlockScan<Acc, 256>;
    __shared__ typename Scan::TempStorage temp;
    const unsigned                        y = blockIdx.x, ch = blockIdx.y, lane = threadIdx.x;
    src += size_t(y) * stride + ch;
    dst += (size_t(y) + 1) * dst_w * CH + ch;
    if (lane == 0)
        dst[0] = 0;
    Acc carry = 0;
    for (unsigned base = 0; base < unsigned(width); base += 256)
    {
        unsigned x     = base + lane;
        Acc      value = x < unsigned(width) ? src[size_t(x) * CH] : 0, prefix, total;
        Scan(temp).InclusiveSum(value, prefix, total);
        if (x < unsigned(width))
            dst[(size_t(x) + 1) * CH] = static_cast<CT>(carry + prefix);
        carry += total;
        __syncthreads();
    }
}

template<typename CT, int CH>
__global__ void integral_col_prefix_kernel(CT *dst, const int2 ssize, const int dst_w)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= dst_w)
    {
        return;
    }

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        std::conditional_t<std::is_floating_point_v<CT>, double, CT> sum = 0;
        for (int y = 0; y <= ssize.y; ++y)
        {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x))
                             * static_cast<size_t>(CH) + static_cast<size_t>(ch);
            sum += dst[idx];
            dst[idx] = static_cast<CT>(sum);
        }
    }
}

template<typename T, typename CT, int CH>
void launch_integral_kernels(const T *d_src, CT *d_dst, const int2 &ssize, const int sstride, const int dst_w,
                             const int block_size, cudaStream_t stream)
{
    scanRow<T, CT, CH><<<dim3(ssize.y, CH), 256, 0, stream>>>(d_src, d_dst, ssize.x, sstride, dst_w);
    IRT_CHECK_THROW(cudaPeekAtLastError(), "Integral row-prefix kernel launch failed: ch=%d src=%dx%d", CH, ssize.x,
                    ssize.y);

    const int col_grid_size = (dst_w + block_size - 1) / block_size;
    integral_col_prefix_kernel<CT, CH><<<col_grid_size, block_size, 0, stream>>>(d_dst, ssize, dst_w);
    IRT_CHECK_THROW(cudaPeekAtLastError(), "Integral col-prefix kernel launch failed: ch=%d src=%dx%d", CH, ssize.x,
                    ssize.y);
}

template<typename T, typename CT>
void IntegralImpl<T, CT>::RunIntegral(const T *d_src, CT *d_dst, const int2 ssize, const int sstride, const int CH,
                                      cudaStream_t stream)
{
    const int dst_w = ssize.x + 1;
    const int block_size = 256;

    const size_t top_row_elements = irt::checkedSizeMul(static_cast<size_t>(dst_w), static_cast<size_t>(CH),
                                                        "Integral top row elements");
    const size_t top_row_bytes = irt::checkedSizeMul(top_row_elements, sizeof(CT), "Integral top row bytes");
    IRT_CHECK_THROW(cudaMemsetAsync(d_dst, 0, top_row_bytes, stream),
                    "Integral top-row initialization failed: ch=%d src=%dx%d", CH, ssize.x, ssize.y);

    switch (CH)
    {
    case 1:
        launch_integral_kernels<T, CT, 1>(d_src, d_dst, ssize, sstride, dst_w, block_size, stream);
        break;
    case 3:
        launch_integral_kernels<T, CT, 3>(d_src, d_dst, ssize, sstride, dst_w, block_size, stream);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1 or 3");
    }
}

template void IntegralImpl<uint8_t, uint32_t>::RunIntegral(const uint8_t *, uint32_t *, const int2, const int,
                                                           const int, cudaStream_t);
template void IntegralImpl<float, float>::RunIntegral(const float *, float *, const int2, const int, const int,
                                                      cudaStream_t);

} // namespace irt::cvcuda::priv
