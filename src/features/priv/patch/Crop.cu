#include "Crop.cuh"

namespace irt::features::patch {
// Coordinates entering this function are pixel centres in the destination edge coordinate system.
__host__ __device__ bool sample(const Meta &m, const uint8_t *mask, float x, float y, int w, int h, float &sx,
                                float &sy)
{
    sx = fmaf(m.m[1], y, fmaf(m.m[0], x, m.m[2]));
    sy = fmaf(m.m[3], x, fmaf(m.m[4], y, m.m[5]));
    if (x < m.x0 || x >= m.x1 || y < m.y0 || y >= m.y1 || sx < 0 || sx >= w || sy < 0 || sy >= h)
        return false;
    if (m.offset < 0)
        return true;
    int ix = min(w - 1, int(sx + .5f)) - m.left, iy = min(h - 1, int(sy + .5f)) - m.top;
    return unsigned(ix) < unsigned(m.maskW) && unsigned(iy) < unsigned(m.maskH) && mask[m.offset + iy * m.maskW + ix];
}

__host__ __device__ float patchCoverage(const Meta &meta, const uint8_t *masks, int w, int h, int dw, int dh, int grid,
                                        int i)
{
    int hits = 0;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            float sx, sy;
            hits += sample(meta, masks, (i % grid + (x + .5f) / 4) * dw / grid, (i / grid + (y + .5f) / 4) * dh / grid,
                           w, h, sx, sy);
        }
    return hits / 16.f;
}

__global__ void coverage(const Meta *metas, const uint8_t *masks, int w, int h, int dw, int dh, int grid, float *out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= grid * grid)
        return;
    out[b * grid * grid + i] = patchCoverage(metas[b], masks, w, h, dw, dh, grid, i);
}
} // namespace irt::features::patch

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace irt::features::patch {
template<int Kind, bool Packed>
__host__ __device__ void writePixel(const uint8_t *src, int w, int h, size_t step, int ch, int b, int x, int y, int dw,
                                    int dh, float sx, float sy, bool ok, void *out, const uint8_t *lut)
{
    int            a = ok ? int(sx) : 0, c = ok ? int(sy) : 0;
    const uint8_t *r = src + size_t(c) * step, *r1 = src + size_t(min(c + 1, h - 1)) * step;
    float          fx = sx - a, fy = sy - c;
#ifdef __CUDA_ARCH__
#    pragma unroll
#endif
    for (int i = 0; i < 3; i++)
    {
        float   v    = 0;
        uint8_t code = 0;
        if (ok)
        {
            int   z = ch == 1 ? 0 : 2 - i, l = a * ch + z, hx = min(a + 1, w - 1) * ch + z;
            float top = fmaf(fx, float(int(r[hx]) - r[l]), float(r[l])),
                  bot = fmaf(fx, float(int(r1[hx]) - r1[l]), float(r1[l]));
            if constexpr (Kind == 3)
                code = lut[i * 256 + max(0, min(255, int(nearbyintf(fmaf(fy, bot - top, top)))))];
            float iv = i == 0 ? 1.f / .229f : i == 1 ? 1.f / .224f : 1.f / .225f;
            v        = fmaf(fmaf(fy, bot - top, top), iv / 255.f, -(i == 0 ? .485f : i == 1 ? .456f : .406f) * iv);
        }
        size_t j = Packed ? ((size_t(b) * ((dh + 15) / 16) + y / 16) * ((dw + 15) / 16) + x / 16) * 768 + i * 256
                                + (y % 16) * 16 + x % 16
                          : ((size_t(b) * 3 + i) * dh + y) * dw + x;
        if (Kind == 3)
            static_cast<uint8_t *>(out)[j] = code;
        else if constexpr (Kind == 0)
            static_cast<float *>(out)[j] = v;
        else if constexpr (Kind == 1)
            static_cast<__half *>(out)[j] = __float2half(v);
        else
            static_cast<__nv_fp8_e4m3 *>(out)[j] = __nv_fp8_e4m3(v * 128);
    }
}

void cropHost(const uint8_t *src, int w, int h, size_t step, int ch, const Meta *metas, const uint8_t *mask, int n,
              int dw, int dh, void *out, int kind, bool packed, int grid, float *weights)
{
    for (int b = 0; b < n; ++b)
    {
        for (int y = 0; y < dh; ++y)
            for (int x = 0; x < dw; ++x)
            {
                float      sx, sy;
                const bool ok = sample(metas[b], mask, x + .5f, y + .5f, w, h, sx, sy);
                if (packed && kind == 2)
                    writePixel<2, true>(src, w, h, step, ch, b, x, y, dw, dh, sx, sy, ok, out, nullptr);
                else if (packed)
                    writePixel<1, true>(src, w, h, step, ch, b, x, y, dw, dh, sx, sy, ok, out, nullptr);
                else if (kind == 1)
                    writePixel<1, false>(src, w, h, step, ch, b, x, y, dw, dh, sx, sy, ok, out, nullptr);
                else
                    writePixel<0, false>(src, w, h, step, ch, b, x, y, dw, dh, sx, sy, ok, out, nullptr);
            }
        for (int i = 0; i < grid * grid; ++i)
            weights[b * grid * grid + i] = patchCoverage(metas[b], mask, w, h, dw, dh, grid, i);
    }
}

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
    writePixel<Kind, Packed>(src, w, h, step, ch, b, x, y, dw, dh, sx, sy, ok, out, lut);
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
