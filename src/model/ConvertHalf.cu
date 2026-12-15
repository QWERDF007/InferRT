#include <cuda_fp16.h>
#include <inferrt/model/Buffers.hpp>

#include <algorithm>

namespace irt::model {
__global__ void castHalf(__half *h, float *f, size_t n, bool toHalf)
{
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)
                    + static_cast<size_t>(threadIdx.x);
         i < n; i += stride)
    {
        if (toHalf)
            h[i] = __float2half(f[i]);
        else
            f[i] = __half2float(h[i]);
    }
}

cudaError_t convertHalf(void *h, float *f, size_t n, bool toHalf, cudaStream_t s)
{
    if (n == 0)
    {
        return cudaSuccess;
    }
    const size_t blocks = std::min<size_t>((n + 255) / 256, 65535);
    castHalf<<<static_cast<unsigned>(blocks), 256, 0, s>>>(static_cast<__half *>(h), f, n, toHalf);
    return cudaGetLastError();
}

} // namespace irt::model