#include "ImageCanvas.hpp"

#include <inferrt/util/CudaCheckError.hpp>

namespace irt::cvcuda::priv {
namespace {
__global__ void canvasKernel(const uint8_t *pixels, float *dst, CanvasParams p, const float *mask,
                             float background_keep)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height)
        return;
    const int    u = x - p.left, v = y - p.top;
    const bool   inside = u >= 0 && v >= 0 && u < p.content_w && v < p.content_h;
    const size_t plane = size_t(p.width) * p.height, i = size_t(y) * p.width + x;
    const float  alpha = mask && inside ? background_keep + (1.f - background_keep) * mask[i] : 1.f;
    for (int c = 0; c < p.channels; ++c)
    {
        const int   k      = p.swap_rb && c != 3 ? 2 - c : c;
        const float raw    = inside ? pixels[size_t(v) * p.pitch + size_t(u) * p.channels + k] : p.pad;
        dst[c * plane + i] = !inside && p.zero_pad ? 0.f : alpha * (raw * p.scale - p.mean[c]) / p.stddev[c];
    }
}
} // namespace

void writeCanvas(const uint8_t *pixels, float *dst, CanvasParams p, const float *mask, float background_keep,
                 cudaStream_t stream)
{
    canvasKernel<<<dim3(1 + (p.width - 1) / 32, 1 + (p.height - 1) / 8), dim3(32, 8), 0, stream>>>(pixels, dst, p, mask,
                                                                                                   background_keep);
    IRT_CHECK_THROW(cudaPeekAtLastError(), "Image tensor canvas launch failed");
}
} // namespace irt::cvcuda::priv
