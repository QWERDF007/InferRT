#include "ImageStride.hpp"
#include "OpAdaptiveThresholdImpl.hpp"

#include "saturate.cuh"

#include <inferrt/core/Exception.hpp>
#include <inferrt/cvcuda/OpAdaptiveThreshold.h>
#include <inferrt/util/CudaCheckError.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdint>

namespace irt::cvcuda::priv {

__device__ __forceinline__ int border_replicate(int p, int len)
{
    return min(max(p, 0), len - 1);
}

template<typename T>
__device__ __forceinline__ T adaptive_max_value(double maxval)
{
    return saturate_cast<T>(maxval);
}

template<typename T>
__device__ __forceinline__ T binary_threshold_value(T src, T mean, T maxval, int delta, bool inverse)
{
    const bool foreground = static_cast<int>(src) > static_cast<int>(mean) - delta;
    return (foreground != inverse) ? maxval : T{0};
}

template<typename T, typename CT, int CH, bool INVERSE>
__global__ void adaptive_threshold_mean_kernel(const T *src, T *dst, const double maxval, const int delta,
                                               const int block_size, const int2 size, const int sstride,
                                               const int dstride, const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
    {
        return;
    }

    const int x      = idx % size.x;
    const int y      = idx / size.x;
    const int radius = block_size / 2;
    const CT  count  = static_cast<CT>(block_size * block_size);

    const int src_base  = y * sstride + x * CH;
    const int dst_base  = y * dstride + x * CH;
    const T   max_value = adaptive_max_value<T>(maxval);

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sum = 0;
        for (int ky = -radius; ky <= radius; ++ky)
        {
            const int yy = border_replicate(y + ky, size.y);
            for (int kx = -radius; kx <= radius; ++kx)
            {
                const int xx = border_replicate(x + kx, size.x);
                sum += src[yy * sstride + xx * CH + c];
            }
        }

        const T mean      = saturate_cast<T>(sum / count);
        dst[dst_base + c] = binary_threshold_value(src[src_base + c], mean, max_value, delta, INVERSE);
    }
}

// Each lane contributes a vertical sum. Neighbouring pixels reuse those sums in shared memory.
template<int CH, bool Inverse>
__global__ void adaptiveMeanTile(const uint8_t *src, uint8_t *dst, int2 size, int src_stride, int dst_stride,
                                 int window, uint8_t high, int delta)
{
    extern __shared__ unsigned sums[];
    const int                  x0 = int(blockIdx.x) * blockDim.x, y = blockIdx.y, ch = blockIdx.z, r = window / 2;
    for (int i = threadIdx.x; i < int(blockDim.x) + 2 * r; i += blockDim.x)
    {
        const int x   = max(0, min(size.x - 1, x0 + i - r));
        unsigned  sum = 0;
        for (int dy = -r; dy <= r; ++dy) sum += src[size_t(max(0, min(size.y - 1, y + dy))) * src_stride + x * CH + ch];
        sums[i] = sum;
    }
    __syncthreads();
    const int x = x0 + threadIdx.x;
    if (x >= size.x)
        return;
    unsigned sum = 0;
    for (int k = 0; k < window; ++k) sum += sums[threadIdx.x + k];
    const int     area = window * window;
    const uint8_t mean = uint8_t((sum + area / 2) / area);
    dst[size_t(y) * dst_stride + x * CH + ch]
        = binary_threshold_value(src[size_t(y) * src_stride + x * CH + ch], mean, high, delta, Inverse);
}

template<typename T, typename CT, typename WT, int CH, bool INVERSE>
__global__ void adaptive_threshold_gaussian_kernel(const T *src, T *dst, const WT *weights, const double maxval,
                                                   const int delta, const int block_size, const int2 size,
                                                   const int sstride, const int dstride, const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
    {
        return;
    }

    const int x      = idx % size.x;
    const int y      = idx / size.x;
    const int radius = block_size / 2;

    const int src_base  = y * sstride + x * CH;
    const int dst_base  = y * dstride + x * CH;
    const T   max_value = adaptive_max_value<T>(maxval);

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sum = 0;
        for (int ky = -radius; ky <= radius; ++ky)
        {
            const int yy = border_replicate(y + ky, size.y);
            for (int kx = -radius; kx <= radius; ++kx)
            {
                const int xx = border_replicate(x + kx, size.x);
                const int wy = ky + radius;
                const int wx = kx + radius;
                sum += weights[wy * block_size + wx] * src[yy * sstride + xx * CH + c];
            }
        }

        const T mean      = saturate_cast<T>(sum);
        dst[dst_base + c] = binary_threshold_value(src[src_base + c], mean, max_value, delta, INVERSE);
    }
}

template<typename T, typename CT, int CH, bool INVERSE>
__global__ void adaptive_threshold_percentage_kernel(const T *src, T *dst, const double maxval, const double percentage,
                                                     const int block_size, const int2 size, const int sstride,
                                                     const int dstride, const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
    {
        return;
    }

    const int x      = idx % size.x;
    const int y      = idx / size.x;
    const int radius = block_size / 2;

    const int src_base  = y * sstride + x * CH;
    const int dst_base  = y * dstride + x * CH;
    const T   max_value = adaptive_max_value<T>(maxval);

    const int y1    = max(y - radius, 0);
    const int y2    = min(y + radius, size.y - 1);
    const int x1    = max(x - radius, 0);
    const int x2    = min(x + radius, size.x - 1);
    const int count = (x2 - x1 + 1) * (y2 - y1 + 1);

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sum = 0;
        for (int yy = y1; yy <= y2; ++yy)
        {
            for (int xx = x1; xx <= x2; ++xx)
            {
                sum += src[yy * sstride + xx * CH + c];
            }
        }

        const bool below  = static_cast<double>(src[src_base + c]) * count < static_cast<double>(sum) * percentage;
        dst[dst_base + c] = (below == INVERSE) ? max_value : T{0};
    }
}

template<typename T, typename CT, int CH>
void launch_mean_kernel(const T *d_src, T *d_dst, const double maxval, const int delta, const int block_size,
                        const int2 &size, const int sstride, const int dstride, const int N, const int grid_size,
                        const int cuda_block_size, const bool inverse, cudaStream_t stream)
{
    if (block_size <= 255 && size.y <= 65535)
    {
        constexpr int lanes = 128;
        dim3          tiles((size.x + lanes - 1) / lanes, size.y, CH);
        size_t        smem = (lanes + block_size - 1) * sizeof(unsigned);
        const auto    high = cv::saturate_cast<uint8_t>(maxval);
        if (inverse)
            adaptiveMeanTile<CH, true>
                <<<tiles, lanes, smem, stream>>>(d_src, d_dst, size, sstride, dstride, block_size, high, delta);
        else
            adaptiveMeanTile<CH, false>
                <<<tiles, lanes, smem, stream>>>(d_src, d_dst, size, sstride, dstride, block_size, high, delta);
        return;
    }
    if (inverse)
    {
        adaptive_threshold_mean_kernel<T, CT, CH, true><<<grid_size, cuda_block_size, 0, stream>>>(
            d_src, d_dst, maxval, delta, block_size, size, sstride, dstride, N);
    }
    else
    {
        adaptive_threshold_mean_kernel<T, CT, CH, false><<<grid_size, cuda_block_size, 0, stream>>>(
            d_src, d_dst, maxval, delta, block_size, size, sstride, dstride, N);
    }
}

template<typename T, typename CT, typename WT, int CH>
void launch_gaussian_kernel(const T *d_src, T *d_dst, const WT *d_weights, const double maxval, const int delta,
                            const int block_size, const int2 &size, const int sstride, const int dstride, const int N,
                            const int grid_size, const int cuda_block_size, const bool inverse, cudaStream_t stream)
{
    if (inverse)
    {
        adaptive_threshold_gaussian_kernel<T, CT, WT, CH, true><<<grid_size, cuda_block_size, 0, stream>>>(
            d_src, d_dst, d_weights, maxval, delta, block_size, size, sstride, dstride, N);
    }
    else
    {
        adaptive_threshold_gaussian_kernel<T, CT, WT, CH, false><<<grid_size, cuda_block_size, 0, stream>>>(
            d_src, d_dst, d_weights, maxval, delta, block_size, size, sstride, dstride, N);
    }
}

template<typename T, typename CT, int CH>
void launch_percentage_kernel(const T *d_src, T *d_dst, const double maxval, const double percentage,
                              const int block_size, const int2 &size, const int sstride, const int dstride, const int N,
                              const int grid_size, const int cuda_block_size, const bool inverse, cudaStream_t stream)
{
    if (inverse)
    {
        adaptive_threshold_percentage_kernel<T, CT, CH, true><<<grid_size, cuda_block_size, 0, stream>>>(
            d_src, d_dst, maxval, percentage, block_size, size, sstride, dstride, N);
    }
    else
    {
        adaptive_threshold_percentage_kernel<T, CT, CH, false><<<grid_size, cuda_block_size, 0, stream>>>(
            d_src, d_dst, maxval, percentage, block_size, size, sstride, dstride, N);
    }
}

template<typename T>
void AdaptiveThresholdImpl<T>::RunAdaptiveThreshold(const T *d_src, T *d_dst, const int2 size, const int sstride,
                                                    const int dstride, const int CH, const double maxval,
                                                    const int adaptive_method, const int threshold_type,
                                                    const int block_size, const double param, const float *d_weights,
                                                    cudaStream_t stream)
{
    const int  N               = size.x * size.y;
    const int  cuda_block_size = 256;
    const int  grid_size       = (N + cuda_block_size - 1) / cuda_block_size;
    const bool inverse         = threshold_type == cv::THRESH_BINARY_INV;
    const int  delta           = inverse ? static_cast<int>(std::floor(param)) : static_cast<int>(std::ceil(param));

    if (adaptive_method == cv::ADAPTIVE_THRESH_MEAN_C)
    {
        switch (CH)
        {
        case 1:
            launch_mean_kernel<T, float, 1>(d_src, d_dst, maxval, delta, block_size, size, sstride, dstride, N,
                                            grid_size, cuda_block_size, inverse, stream);
            break;
        case 3:
            launch_mean_kernel<T, float, 3>(d_src, d_dst, maxval, delta, block_size, size, sstride, dstride, N,
                                            grid_size, cuda_block_size, inverse, stream);
            break;
        default:
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1 or 3");
        }
    }
    else if (adaptive_method == cv::ADAPTIVE_THRESH_GAUSSIAN_C)
    {
        switch (CH)
        {
        case 1:
            launch_gaussian_kernel<T, float, float, 1>(d_src, d_dst, d_weights, maxval, delta, block_size, size,
                                                       sstride, dstride, N, grid_size, cuda_block_size, inverse,
                                                       stream);
            break;
        case 3:
            launch_gaussian_kernel<T, float, float, 3>(d_src, d_dst, d_weights, maxval, delta, block_size, size,
                                                       sstride, dstride, N, grid_size, cuda_block_size, inverse,
                                                       stream);
            break;
        default:
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1 or 3");
        }
    }
    else if (adaptive_method == irt::cvcuda::ADAPTIVE_THRESH_PERCENTAGE)
    {
        switch (CH)
        {
        case 1:
            launch_percentage_kernel<T, uint32_t, 1>(d_src, d_dst, maxval, param, block_size, size, sstride, dstride, N,
                                                     grid_size, cuda_block_size, inverse, stream);
            break;
        case 3:
            launch_percentage_kernel<T, uint32_t, 3>(d_src, d_dst, maxval, param, block_size, size, sstride, dstride, N,
                                                     grid_size, cuda_block_size, inverse, stream);
            break;
        default:
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1 or 3");
        }
    }
    else
    {
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Adaptive threshold method not implemented: %d",
                        adaptive_method);
    }

    IRT_CHECK_THROW(cudaPeekAtLastError(),
                    "AdaptiveThreshold kernel launch failed: method=%d type=%d ch=%d size=%dx%d block=%d",
                    adaptive_method, threshold_type, CH, size.x, size.y, block_size);
}

template void AdaptiveThresholdImpl<uint8_t>::RunAdaptiveThreshold(const uint8_t *, uint8_t *, const int2, const int,
                                                                   const int, const int, const double, const int,
                                                                   const int, const int, const double, const float *,
                                                                   cudaStream_t);

} // namespace irt::cvcuda::priv

namespace irt::cvcuda {
namespace {
template<bool Vertical>
__global__ void gaussianPass(const uint8_t *src, size_t src_step, uint8_t *dst, size_t dst_step, float *scratch, int w,
                             int h, int channels, const float *filter, int n, int delta, uint8_t high, bool inverse)
{
    const int x = int(blockIdx.x) * blockDim.x + threadIdx.x, y = int(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    for (int c = 0; c < channels; ++c)
    {
        float sum = 0;
        for (int i = 0; i < n; ++i)
        {
            const int  k   = i - n / 2;
            const auto val = Vertical
                               ? scratch[(size_t(max(0, min(h - 1, y + k))) * w + x) * channels + c]
                               : float(src[size_t(y) * src_step + size_t(max(0, min(w - 1, x + k))) * channels + c]);
            sum            = fmaf(filter[i], val, sum);
        }
        if constexpr (Vertical)
        {
            auto mean                                    = uint8_t(max(0, min(255, __float2int_rn(sum))));
            dst[size_t(y) * dst_step + x * channels + c] = priv::binary_threshold_value(
                src[size_t(y) * src_step + x * channels + c], mean, high, delta, inverse);
        }
        else
            scratch[(size_t(y) * w + x) * channels + c] = sum;
    }
}
} // namespace

IRTStatus adaptiveThresholdGaussian(DeviceImageView src, uint8_t *dst, size_t dst_step, int channels, double high,
                                    int type, int window, double delta, const float *weights, float *scratch,
                                    size_t elements, cudaStream_t stream)
{
    return ProtectCall(
        [&]
        {
            const int pitch = priv::imageStride<uint8_t>(src.width, src.height, channels, src.step_bytes);
            const int out   = priv::imageStride<uint8_t>(src.width, src.height, channels, dst_step);
            if (!src.data || !dst || !scratch || !weights || (channels != 1 && channels != 3) || window <= 1
                || !(window % 2) || (type != cv::THRESH_BINARY && type != cv::THRESH_BINARY_INV)
                || elements < size_t(src.width) * src.height * channels)
                throw Exception(Status::ERROR_INVALID_ARGUMENT,
                                "Invalid separable Gaussian threshold buffers or options");
            const bool inv = type == cv::THRESH_BINARY_INV;
            const int  d   = int(inv ? std::floor(delta) : std::ceil(delta));
            dim3       block(32, 8), grid(1 + (src.width - 1) / 32, 1 + (src.height - 1) / 8);
            gaussianPass<false><<<grid, block, 0, stream>>>(src.data, pitch, dst, out, scratch, src.width, src.height,
                                                            channels, weights, window, d,
                                                            cv::saturate_cast<uint8_t>(high), inv);
            IRT_CHECK_THROW(cudaPeekAtLastError(), "Gaussian horizontal pass");
            gaussianPass<true><<<grid, block, 0, stream>>>(src.data, pitch, dst, out, scratch, src.width, src.height,
                                                           channels, weights, window, d,
                                                           cv::saturate_cast<uint8_t>(high), inv);
            IRT_CHECK_THROW(cudaPeekAtLastError(), "Gaussian vertical pass");
        });
}
} // namespace irt::cvcuda
