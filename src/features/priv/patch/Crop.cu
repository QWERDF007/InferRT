#include "Crop.cuh"

namespace irt::features::patch {
// Coordinates entering this function are pixel centres in the destination edge coordinate system.
__device__ bool sample(const Meta &m, const uint8_t *mask, float x, float y, int w, int h, float &sx, float &sy)
{
    sx = m.m[0] * x + m.m[1] * y + m.m[2];
    sy = m.m[3] * x + m.m[4] * y + m.m[5];
    if (x < m.x0 || x >= m.x1 || y < m.y0 || y >= m.y1 || sx < 0 || sx >= w || sy < 0 || sy >= h)
        return false;
    if (m.offset < 0)
        return true;
    int ix = min(w - 1, int(sx + .5f)) - m.left, iy = min(h - 1, int(sy + .5f)) - m.top;
    return unsigned(ix) < unsigned(m.maskW) && unsigned(iy) < unsigned(m.maskH) && mask[m.offset + iy * m.maskW + ix];
}

__global__ void crop(const uint8_t *src, int w, int h, int step, int ch, const Meta *metas, const uint8_t *masks,
                     int dw, int dh, float *out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y, n = dw * dh;
    if (i >= n)
        return;
    float x, y;
    bool  ok = sample(metas[b], masks, i % dw + .5f, i / dw + .5f, w, h, x, y);
    for (int c = 0; c < 3; ++c)
    {
        float val = 0;
        if (ok)
        {
            int x0 = int(x), y0 = int(y), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1), k = ch == 1 ? 0 : 2 - c;
            const auto *a  = src + size_t(y0) * step + k;
            const auto *d  = src + size_t(y1) * step + k;
            float       fx = x - x0, fy = y - y0;
            float       v
                = (1 - fy) * ((1 - fx) * a[x0 * ch] + fx * a[x1 * ch]) + fy * ((1 - fx) * d[x0 * ch] + fx * d[x1 * ch]);
            val = (v / 255.f - (c == 0 ? .485f : c == 1 ? .456f : .406f)) / (c == 0 ? .229f : c == 1 ? .224f : .225f);
        }
        out[(b * 3 + c) * n + i] = val;
    }
}

__global__ void coverage(const Meta *metas, const uint8_t *masks, int w, int h, int dw, int dh, int grid, float *out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= grid * grid)
        return;
    int hits = 0;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            float sx, sy;
            hits += sample(metas[b], masks, (i % grid + (x + .5f) / 4) * dw / grid,
                           (i / grid + (y + .5f) / 4) * dh / grid, w, h, sx, sy);
        }
    out[b * grid * grid + i] = hits / 16.f;
}
} // namespace irt::features::patch

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace irt::features::patch {
// Axis-aligned rectangles share 16 x and 16 y coordinates. Other shapes use the same output contract.
template<int Kind, bool Packed>
__global__ void tileCrop(const uint8_t *src, int w, int h, int step, int ch, const Meta *meta, const uint8_t *masks,
                         int dw, int dh, void *out, const uint8_t *lut)
{
    int              t = threadIdx.x, b = blockIdx.z, x = blockIdx.x * 16 + t % 16, y = blockIdx.y * 16 + t / 16;
    const Meta      &m = meta[b];
    __shared__ float ax[16], ay[16];
    bool             axis = m.offset < 0 && m.m[1] == 0 && m.m[3] == 0;
    if (axis)
    {
        if (t < 16)
        {
            ax[t] = fmaf(m.m[0], blockIdx.x * 16 + t + .5f, m.m[2]);
            ay[t] = fmaf(m.m[4], blockIdx.y * 16 + t + .5f, m.m[5]);
        }
        __syncthreads();
    }
    if (x >= dw || y >= dh)
        return;
    float sx, sy;
    bool  ok;
    if (axis)
    {
        sx = ax[t % 16];
        sy = ay[t / 16];
        ok = x + .5f >= m.x0 && x + .5f < m.x1 && y + .5f >= m.y0 && y + .5f < m.y1 && sx >= 0 && sy >= 0 && sx < w
          && sy < h;
    }
    else
        ok = sample(m, masks, x + .5f, y + .5f, w, h, sx, sy);
    int            a = ok ? int(sx) : 0, c = ok ? int(sy) : 0;
    const uint8_t *r = src + size_t(c) * step, *r1 = src + size_t(min(c + 1, h - 1)) * step;
    float          fx = sx - a, fy = sy - c;
#pragma unroll
    for (int i = 0; i < 3; i++)
    {
        float   v    = 0;
        uint8_t code = 0;
        if (ok)
        {
            int   z = ch == 1 ? 0 : 2 - i, l = a * ch + z, hx = min(a + 1, w - 1) * ch + z;
            float top = r[l] + fx * (int(r[hx]) - r[l]), bot = r1[l] + fx * (int(r1[hx]) - r1[l]);
            if (Kind == 3)
                code = lut[i * 256 + max(0, min(255, __float2int_rn(top + fy * (bot - top))))];
            float iv = i == 0 ? 1.f / .229f : i == 1 ? 1.f / .224f : 1.f / .225f;
            v        = (top + fy * (bot - top)) * (iv / 255.f) - (i == 0 ? .485f : i == 1 ? .456f : .406f) * iv;
        }
        size_t j = Packed ? ((size_t(b) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 768 + i * 256 + t
                          : ((size_t(b) * 3 + i) * dh + y) * dw + x;
        if (Kind == 3)
            static_cast<uint8_t *>(out)[j] = code;
        else if (Kind == 0)
            static_cast<float *>(out)[j] = v;
        else if (Kind == 1)
            static_cast<__half *>(out)[j] = __float2half(v);
        else
            static_cast<__nv_fp8_e4m3 *>(out)[j] = __nv_fp8_e4m3(v * 128);
    }
}

void cropDirect(const uint8_t *src, int w, int h, int step, int ch, const Meta *m, const uint8_t *mask, int n, int dw,
                int dh, void *out, int kind, bool packed, int grid, float *weights, cudaStream_t s, const uint8_t *lut)
{
    dim3 tiles((dw + 15) / 16, (dh + 15) / 16, n);
#define C(K, P) tileCrop<K, P><<<tiles, 256, 0, s>>>(src, w, h, step, ch, m, mask, dw, dh, out, lut)
    if (packed)
    {
        if (kind == 3)
        {
            C(3, true);
        }
        else if (kind == 2)
        {
            C(2, true);
        }
        else
        {
            C(1, true);
        }
    }
    else if (kind == 1)
    {
        C(1, false);
    }
    else
    {
        C(0, false);
    }
    if (weights)
        coverage<<<dim3((grid * grid + 255) / 256, n), 256, 0, s>>>(m, mask, w, h, dw, dh, grid, weights);
}
} // namespace irt::features::patch

#include <cuda_fp16.h>

namespace irt::features::patch {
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

} // namespace irt::features::patch