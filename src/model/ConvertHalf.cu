#include <cuda_fp16.h>
#include <inferrt/model/Buffers.hpp>

namespace irt::model {
__global__ void castHalf(__half *h, float *f, size_t n, bool toHalf)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (toHalf)
            h[i] = __float2half(f[i]);
        else
            f[i] = __half2float(h[i]);
    }
}

cudaError_t convertHalf(void *h, float *f, size_t n, bool toHalf, cudaStream_t s)
{
    castHalf<<<unsigned((n + 255) / 256), 256, 0, s>>>(static_cast<__half *>(h), f, n, toHalf);
    return cudaGetLastError();
}

} // namespace irt::model