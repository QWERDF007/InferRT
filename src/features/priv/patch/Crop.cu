#include "Crop.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <cmath>

namespace irt::features::patch {
namespace {

constexpr Status kParam = Status::ERROR_INVALID_ARGUMENT;

void requirePatch(bool ok, const char *message)
{
    if (!ok)
        throw Exception(kParam, "%s", message);
}

__host__ __device__ bool insideCanvas(const Meta &m, float x, float y, int w, int h)
{
    return x >= m.padX && x < w - m.padX && y >= m.padY && y < h - m.padY;
}

__host__ __device__ bool axisAligned(const Meta &m)
{
    return m.offset < 0 && m.m[1] == 0.0f && m.m[3] == 0.0f;
}

__host__ __device__ float axisCoordinate(float scale, float offset, int pixel)
{
    return fmaf(scale, pixel + 0.5f, offset);
}

// Coordinates entering this function are pixel centres in the destination edge coordinate system.
__host__ __device__ bool sample(const Meta &m, const uint8_t *mask, float x, float y, int w, int h, float &sx,
                                float &sy)
{
    sx = m.m[0] * x + m.m[1] * y + m.m[2];
    sy = m.m[3] * x + m.m[4] * y + m.m[5];
    if (sx < 0.0f || sx >= w || sy < 0.0f || sy >= h)
        return false;
    if (m.offset < 0)
        return true;
    int ix = min(w - 1, int(sx + 0.5f)) - m.left;
    int iy = min(h - 1, int(sy + 0.5f)) - m.top;
    return unsigned(ix) < unsigned(m.maskW) && unsigned(iy) < unsigned(m.maskH) && mask[m.offset + iy * m.maskW + ix];
}

__host__ __device__ uint8_t computeSquareCoverageCell(const Meta &m, const uint8_t *mask, int iw, int ih, int dw,
                                                      int dh, int k)
{
    if (m.padX > 0.0f || m.padY > 0.0f)
    {
        int   hits = 0;
        float x0   = fmaxf((k % 4) * dw * 0.25f, m.padX);
        float x1   = fminf((k % 4 + 1) * dw * 0.25f, dw - m.padX);
        float y0   = fmaxf((k / 4) * dh * 0.25f, m.padY);
        float y1   = fminf((k / 4 + 1) * dh * 0.25f, dh - m.padY);
        if (x1 > x0 && y1 > y0)
        {
            for (int j = 0; j < 16; ++j)
            {
                float sx, sy;
                hits += sample(m, mask, x0 + (j % 4 + 0.5f) * (x1 - x0) * 0.25f,
                               y0 + (j / 4 + 0.5f) * (y1 - y0) * 0.25f, iw, ih, sx, sy);
            }
        }
        const float val = 255.0f * hits * fmaxf(0.0f, x1 - x0) * fmaxf(0.0f, y1 - y0) / (dw * dh);
#ifdef __CUDA_ARCH__
        return static_cast<uint8_t>(__float2int_rn(val));
#else
        return static_cast<uint8_t>(std::llrint(val));
#endif
    }

    float w        = hypotf(m.m[0], m.m[3]) * dw;
    float h        = hypotf(m.m[1], m.m[4]) * dh;
    float side     = fmaxf(w, h);
    float cell     = side * 0.25f;
    float x        = (k % 4) * cell - (side - w) * 0.5f;
    float y        = (k / 4) * cell - (side - h) * 0.5f;
    float x0       = fmaxf(0.0f, x);
    float x1       = fminf(w, x + cell);
    float y0       = fmaxf(0.0f, y);
    float y1       = fminf(h, y + cell);
    float fraction = 0.0f;
    if (m.offset < 0 && m.m[1] == 0.0f && m.m[3] == 0.0f && m.m[0] > 0.0f && m.m[4] > 0.0f)
    {
        float left = m.m[2] + 0.5f;
        float top  = m.m[5] + 0.5f;
        fraction   = fmaxf(0.0f, fminf(x1, iw - left) - fmaxf(x0, -left)) / cell
                 * (fmaxf(0.0f, fminf(y1, ih - top) - fmaxf(y0, -top)) / cell);
    }
    else if (x1 > x0 && y1 > y0)
    {
        int hit = 0;
        for (int j = 0; j < 16; ++j)
        {
            float sx, sy;
            hit += sample(m, mask, (x0 + (j % 4 + 0.5f) * (x1 - x0) * 0.25f) * dw / w,
                          (y0 + (j / 4 + 0.5f) * (y1 - y0) * 0.25f) * dh / h, iw, ih, sx, sy);
        }
        fraction = hit / 16.0f * ((x1 - x0) / cell) * ((y1 - y0) / cell);
    }
    const float clamped = 255.0f * fminf(1.0f, fraction);
#ifdef __CUDA_ARCH__
    return static_cast<uint8_t>(__float2int_rn(clamped));
#else
    return static_cast<uint8_t>(std::llrint(clamped));
#endif
}

__global__ void squareCoverageKernel(const Meta *meta, const uint8_t *mask, int iw, int ih, int dw, int dh,
                                     uint8_t *out)
{
    const int k        = threadIdx.x;
    const int b        = blockIdx.x;
    out[b * 16 + k]    = computeSquareCoverageCell(meta[b], mask, iw, ih, dw, dh, k);
}

__host__ __device__ float patchCoverage(const Meta &meta, const uint8_t *masks, int w, int h, int dw, int dh, int grid,
                                        int i)
{
    int hits = 0;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            float       sx, sy;
            const float px = (i % grid + (x + 0.5f) * 0.25f) * dw / grid;
            const float py = (i / grid + (y + 0.5f) * 0.25f) * dh / grid;
            hits += insideCanvas(meta, px, py, dw, dh) && sample(meta, masks, px, py, w, h, sx, sy);
        }
    return hits / 16.0f;
}

__global__ void coverageKernel(const Meta *metas, const uint8_t *masks, int w, int h, int dw, int dh, int grid,
                               float *out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= grid * grid)
        return;
    out[b * grid * grid + i] = patchCoverage(metas[b], masks, w, h, dw, dh, grid, i);
}

template<int Kind, bool Packed>
__host__ __device__ void writePixel(const uint8_t *src, int w, int h, size_t step, int ch, int b, int x, int y, int dw,
                                    int dh, const Meta &m, float sx, float sy, bool ok, void *out,
                                    const uint8_t *lut)
{
    int            a = ok ? int(sx) : 0, c = ok ? int(sy) : 0;
    const size_t   pitch   = m.srcPitch ? size_t(m.srcPitch) : step;
    const bool     stencil = m.srcPitch < 0;
    const uint8_t *r = src, *r1 = src;
    if (ok && !stencil)
    {
        r  = src + m.srcOffset + size_t(c - m.srcY) * pitch;
        r1 = r + (c + 1 < h ? pitch : 0);
    }
    uint32_t packed4 = 0;
    if (ok && stencil)
        packed4 = reinterpret_cast<const uint32_t *>(src + m.srcOffset)[(y - m.srcY) * (-1 - m.srcPitch) + x - m.srcX];

    float fx = sx - a, fy = sy - c;
#ifdef __CUDA_ARCH__
#    pragma unroll
#endif
    for (int i = 0; i < 3; ++i)
    {
        float   v    = 0.0f;
        uint8_t code = 0;
        if (ok)
        {
            int   z  = ch == 1 ? 0 : 2 - i;
            int   tl = 0, tr = 0, bl = 0, br = 0;
            if (stencil)
            {
                tl = int(packed4 & 255u);
                tr = int((packed4 >> 8) & 255u);
                bl = int((packed4 >> 16) & 255u);
                br = int(packed4 >> 24);
            }
            else
            {
                int l  = (a - m.srcX) * ch + z;
                int hx = (min(a + 1, w - 1) - m.srcX) * ch + z;
                tl     = r[l];
                tr     = r[hx];
                bl     = r1[l];
                br     = r1[hx];
            }
            // Make rounding identical on the host and device before the final FP16 conversion.
            float top = fmaf(fx, float(tr - tl), float(tl));
            float bot = fmaf(fx, float(br - bl), float(bl));
            float pix = fmaf(fy, bot - top, top);
            if constexpr (Kind == 3)
                code = lut[i * 256 + max(0, min(255, int(nearbyintf(pix))))];
            float iv = i == 0 ? 1.0f / 0.229f : i == 1 ? 1.0f / 0.224f : 1.0f / 0.225f;
            v        = fmaf(pix, iv / 255.0f, -(i == 0 ? 0.485f : i == 1 ? 0.456f : 0.406f) * iv);
        }
        size_t j = Packed ? ((size_t(b) * ((dh + 15) / 16) + y / 16) * ((dw + 15) / 16) + x / 16) * 768 + i * 256
                                + (y % 16) * 16 + x % 16
                          : ((size_t(b) * 3 + i) * dh + y) * dw + x;
        if constexpr (Kind == 3)
            static_cast<uint8_t *>(out)[j] = code;
        else if constexpr (Kind == 0)
            static_cast<float *>(out)[j] = v;
        else if constexpr (Kind == 1)
            static_cast<__half *>(out)[j] = __float2half(v);
        else
            static_cast<__nv_fp8_e4m3 *>(out)[j] = __nv_fp8_e4m3(v * 128.0f);
    }
}

template<int Kind, bool Packed>
__global__ void tileCrop(const uint8_t *src, int w, int h, int step, int ch, const Meta *meta, const uint8_t *masks,
                         int dw, int dh, void *out, float *patchWeights, const uint8_t *lut)
{
    int              t = threadIdx.x, b = blockIdx.z, x = blockIdx.x * 16 + t % 16, y = blockIdx.y * 16 + t / 16;
    const Meta      &m = meta[b];
    __shared__ float ax[16], ay[16];
    const bool       axis = axisAligned(m);
    if (axis)
    {
        if (t < 16)
        {
            ax[t] = axisCoordinate(m.m[0], m.m[2], blockIdx.x * 16 + t);
            ay[t] = axisCoordinate(m.m[4], m.m[5], blockIdx.y * 16 + t);
        }
        __syncthreads();
    }
    if (x >= dw || y >= dh)
        return;
    float sx = 0.0f, sy = 0.0f;
    bool  ok = false;
    if (axis)
    {
        sx = ax[t % 16];
        sy = ay[t / 16];
        ok = sx >= 0.0f && sy >= 0.0f && sx < w && sy < h;
    }
    else
    {
        ok = sample(m, masks, x + 0.5f, y + 0.5f, w, h, sx, sy);
    }
    ok = ok && insideCanvas(m, x + 0.5f, y + 0.5f, dw, dh);
    if (patchWeights)
    {
        int hits = __syncthreads_count(ok);
        if (!t)
            patchWeights[(b * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = hits / 256.0f;
    }
    writePixel<Kind, Packed>(src, w, h, step, ch, b, x, y, dw, dh, m, sx, sy, ok, out, lut);
}

struct LocalMap
{
    float rw, rh, major, minor, len, origin, scale, left, top;
    bool  vert;

    __host__ __device__ LocalMap(const Meta &m, const CropTile &tile, int width)
    {
        rw     = hypotf(m.m[0], m.m[3]);
        rh     = hypotf(m.m[1], m.m[4]);
        vert   = rh > rw;
        major  = fmaxf(rw, rh);
        minor  = fminf(rw, rh);
        len    = major / tile.count;
        origin = tile.part * len;
        scale  = fminf(width / len, 48.0f / minor);
        left   = origin + (len - width / scale) * 0.5f;
        top    = (minor - 48.0f / scale) * 0.5f;
    }
};

template<bool Fp8>
__host__ __device__ void writeLocalPixel(const uint8_t *src, int iw, int ih, size_t pitch, int ch, const Meta &m,
                                         const CropTile &tile, const LocalMap &map, int width, int b, int bx, int by,
                                         int t, int x, int y, float sx, float sy, bool ok, void *input)
{
    for (int c = 0; c < 3; ++c)
    {
        float val = 0.0f;
        if (ok)
        {
            int    a = int(sx), q = int(sy), k = ch == 1 ? 0 : 2 - c;
            size_t stride = m.srcPitch ? size_t(m.srcPitch) : pitch;
            int    tl = 0, tr = 0, bl = 0, br = 0;
            if (m.srcPitch == -1)
            {
                int      pixel = tile.part * width * 48 + (map.vert ? x * 48 + y : y * width + x);
                uint32_t p     = reinterpret_cast<const uint32_t *>(src + m.srcOffset)[pixel];
                tl             = p & 255;
                tr             = (p >> 8) & 255;
                bl             = (p >> 16) & 255;
                br             = p >> 24;
            }
            else
            {
                const auto *row  = src + m.srcOffset + size_t(q - m.srcY) * stride;
                const auto *row1 = row + (q + 1 < ih ? stride : 0);
                int         ix   = (a - m.srcX) * ch + k;
                int         ix1  = (min(a + 1, iw - 1) - m.srcX) * ch + k;
                tl               = row[ix];
                tr               = row[ix1];
                bl               = row1[ix];
                br               = row1[ix1];
            }
            float fx = sx - a, fy = sy - q, up = tl + fx * (tr - tl), down = bl + fx * (br - bl);
            float norm = ((up + fy * (down - up)) / 255.0f - (c == 0 ? 0.485f : c == 1 ? 0.456f : 0.406f))
                       / (c == 0 ? 0.229f : c == 1 ? 0.224f : 0.225f);
            val = __half2float(__float2half(norm));
        }
        const size_t dst = ((size_t(b) * 3 + by) * (width / 16) + bx) * 768 + c * 256 + t;
        if constexpr (Fp8)
            static_cast<__nv_fp8_e4m3 *>(input)[dst] = __nv_fp8_e4m3(val * 128.0f);
        else
            static_cast<__half *>(input)[dst] = __float2half(val);
    }
}

template<bool Fp8>
__global__ void cropTileInput(const uint8_t *src, int iw, int ih, int pitch, int ch, const Meta *ms,
                              const uint8_t *poly, const CropTile *tiles, int width, void *input, float *mask)
{
    int      t = threadIdx.x, b = blockIdx.z, x = blockIdx.x * 16 + t % 16, y = blockIdx.y * 16 + t / 16;
    CropTile tile = tiles[b];
    Meta     m    = ms[tile.roi];
    LocalMap map(m, tile, width);
    float    u = map.left + (x + 0.5f) / map.scale;
    float    v = map.top + (y + 0.5f) / map.scale;
    float    sx = 0.0f, sy = 0.0f;
    bool     ok = u >= map.origin && u < map.origin + map.len && v >= 0.0f && v < map.minor
           && sample(m, poly, (map.vert ? v : u) / map.rw, (map.vert ? u : v) / map.rh, iw, ih, sx, sy);
    if (ok)
        ok = sx < iw - 0.5f && sy < ih - 0.5f;
    int hits = __syncthreads_count(ok);
    if (!t)
        mask[(b * 3 + blockIdx.y) * (width / 16) + blockIdx.x] = hits / 256.0f;
    writeLocalPixel<Fp8>(src, iw, ih, size_t(pitch), ch, m, tile, map, width, b, blockIdx.x, blockIdx.y, t, x, y, sx,
                         sy, ok, input);
}

// Area-weight and stitch independently normalized tile descriptors in original ROI order.
// A tile that only covers part of a long cell contributes exactly that fraction.
__global__ void cropTilePool(const float *cls, const float *patches, const float *mask, const Meta *ms,
                             const CropTile *tiles, int width, int d, float *acc)
{
    int              t = threadIdx.x, b = blockIdx.y, cell = int(blockIdx.x) - 1, gw = width / 16;
    auto             tile = tiles[b];
    LocalMap         map(ms[tile.roi], tile, width);
    extern __shared__ float vec[];
    __shared__ float sums[128], coeff[4][4];
    __shared__ int   idx[4][4];
    int              gx   = cell < 0 ? 0 : (map.vert ? cell / 4 : cell % 4);
    int              gy   = cell < 0 ? 0 : (map.vert ? cell % 4 : cell / 4);
    float            cw   = map.major / 4.0f;
    float            lo   = fmaxf(gx * cw, map.origin);
    float            hi   = fminf((gx + 1) * cw, map.origin + map.len);
    float            span = fmaxf(0.0f, hi - lo);
    if (cell >= 0 && span == 0.0f)
        return;
    if (t < 4 && cell >= 0)
    {
        float x = fminf(float(gw - 1),
                        fmaxf(0.0f, ((lo + span * (0.25f + 0.5f * (t % 2)) - map.left) * map.scale) / 16.0f - 0.5f));
        float y = fminf(2.0f, fmaxf(0.0f, (((gy + 0.25f + 0.5f * (t / 2)) * map.minor * 0.25f - map.top) * map.scale)
                                                / 16.0f
                                            - 0.5f));
        int   ix = int(x), iy = int(y);
        float fx = x - ix, fy = y - iy;
        for (int j = 0; j < 4; ++j)
        {
            int k       = (b * 3 + min(2, iy + j / 2)) * gw + min(gw - 1, ix + j % 2);
            idx[t][j]   = k;
            coeff[t][j] = mask[k] * (j % 2 ? fx : 1.0f - fx) * (j / 2 ? fy : 1.0f - fy);
        }
    }
    __syncthreads();
    float sq = 0.0f;
    for (int k = t; k < d; k += 128)
    {
        float val = 0.0f;
        if (cell < 0)
            val = cls[b * d + k];
        else
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) val += patches[size_t(idx[i][j]) * d + k] * coeff[i][j];
        vec[k] = val;
        sq += val * val;
    }
    sums[t] = sq;
    __syncthreads();
    for (int j = 64; j; j /= 2)
    {
        if (t < j)
            sums[t] += sums[t + j];
        __syncthreads();
    }
    float  factor = rsqrtf(fmaxf(1e-24f, sums[0])) * (cell < 0 ? 1.0f / tile.count : span / cw);
    float *dst    = acc + (size_t(tile.roi) * 17 + cell + 1) * d;
    for (int k = t; k < d; k += 128) atomicAdd(dst + k, vec[k] * factor);
}

__global__ void finishTilePool(const float *acc, int d, Vectors out)
{
    int              t = threadIdx.x, b = blockIdx.y, i = blockIdx.x;
    const float     *p = acc + (size_t(b) * 17 + i) * d;
    __shared__ float sum[128];
    float            v = 0.0f;
    for (int k = t; k < d; k += 128) v += p[k] * p[k];
    sum[t] = v;
    __syncthreads();
    for (int j = 64; j; j /= 2)
    {
        if (t < j)
            sum[t] += sum[t + j];
        __syncthreads();
    }
    float inv = rsqrtf(fmaxf(sum[0], 1e-24f));
    if (!t && i)
        out.valid[b * 16 + i - 1] = sum[0] > 1e-16f;
    auto   base   = i ? out.patch : out.cls;
    size_t offset = size_t(i ? b * 16 + i - 1 : b) * out.stride;
    for (int k = t; k < out.stride; k += 128)
    {
        float val = k < d ? p[k] * inv : 0.0f;
        if (out.fp8)
            static_cast<__nv_fp8_e4m3 *>(base)[offset + k] = __nv_fp8_e4m3(val * 256.0f);
        else
            static_cast<__half *>(base)[offset + k] = __float2half(val);
    }
}

// The hidden matrix contains no padding: [CLS, four registers, that tile's patches].
__global__ void joinRows(const __half *patches, const __half *special, const int2 *segments, int d, __half *out)
{
    int  b = blockIdx.y, r = blockIdx.x;
    auto v = segments[b];
    if (r >= v.y)
        return;
    auto src = r < 5 ? special + r * d : patches + (v.x + r - 5 * (b + 1)) * d;
    for (int k = threadIdx.x; k < d; k += blockDim.x) out[(v.x + r) * d + k] = src[k];
}

__global__ void splitRows(const __half *hidden, const int2 *segments, int d, const float *norm, float eps, float *cls,
                          float *patch)
{
    int b = blockIdx.y, r = blockIdx.x, t = threadIdx.x;
    auto v = segments[b];
    if (r >= v.y || (r > 0 && r < 5))
        return;
    auto             src = hidden + (v.x + r) * d;
    auto             dst = r == 0 ? cls + b * d : patch + (v.x + r - 5 * (b + 1)) * d;
    __shared__ float sums[128];
    float            sum = 0.0f;
    for (int j = t; j < d; j += 128) sum += __half2float(src[j]);
    sums[t] = sum;
    __syncthreads();
    for (int step = 64; step; step /= 2)
    {
        if (t < step)
            sums[t] += sums[t + step];
        __syncthreads();
    }
    float mean = sums[0] / d;
    __syncthreads();
    float sq = 0.0f;
    for (int j = t; j < d; j += 128)
    {
        float x = __half2float(src[j]) - mean;
        sq += x * x;
    }
    sums[t] = sq;
    __syncthreads();
    for (int step = 64; step; step /= 2)
    {
        if (t < step)
            sums[t] += sums[t + step];
        __syncthreads();
    }
    float inv = rsqrtf(sums[0] / d + eps);
    for (int j = t; j < d; j += 128) dst[j] = (__half2float(src[j]) - mean) * inv * norm[j] + norm[d + j];
}

} // namespace

void applyLetterbox(Meta &m, int side)
{
    const float w       = std::hypot(m.m[0], m.m[3]);
    const float h       = std::hypot(m.m[1], m.m[4]);
    const float largest = std::max(w, h);
    m.padX              = 0.5f * side * (1.0f - w / largest);
    m.padY              = 0.5f * side * (1.0f - h / largest);
    const float sx = largest / w, sy = largest / h;
    m.m[0] *= sx;
    m.m[3] *= sx;
    m.m[1] *= sy;
    m.m[4] *= sy;
    m.m[2] -= m.padX * m.m[0] + m.padY * m.m[1];
    m.m[5] -= m.padX * m.m[3] + m.padY * m.m[4];
}

TileLayout computeTileLayout(const Meta &m)
{
    const double w     = std::hypot(m.m[0], m.m[3]);
    const double h     = std::hypot(m.m[1], m.m[4]);
    const double ratio = std::max(w, h) / std::min(w, h);
    requirePatch(std::isfinite(ratio) && ratio <= 8192.0, "ROI aspect ratio exceeds 8192:1 limit");
    const int parts = std::max(1, int(std::ceil(ratio / 8.0)));
    return {parts, 48 * std::clamp(int(std::ceil(ratio / parts)), 1, 8)};
}

void shapeCoverage(const Meta *meta, const uint8_t *mask, int count, int iw, int ih, int dw, int dh, uint8_t *area,
                   cudaStream_t stream)
{
    squareCoverageKernel<<<count, 16, 0, stream>>>(meta, mask, iw, ih, dw, dh, area);
}

void shapeCoverageHost(const Meta *meta, const uint8_t *mask, int count, int iw, int ih, int dw, int dh, uint8_t *area)
{
    for (int b = 0; b < count; ++b)
        for (int k = 0; k < 16; ++k) area[b * 16 + k] = computeSquareCoverageCell(meta[b], mask, iw, ih, dw, dh, k);
}

void cropHost(const uint8_t *src, int w, int h, size_t step, int ch, const Meta *metas, const uint8_t *mask, int n,
              int dw, int dh, void *out, int kind, bool packed, int grid, float *weights, bool letterbox)
{
    for (int b = 0; b < n; ++b)
    {
        if (letterbox && weights)
            std::fill_n(weights + b * grid * grid, grid * grid, 0.0f);
        for (int y = 0; y < dh; ++y)
            for (int x = 0; x < dw; ++x)
            {
                float      sx = 0.0f, sy = 0.0f;
                const Meta &m = metas[b];
                bool ok = insideCanvas(m, x + 0.5f, y + 0.5f, dw, dh);
                if (axisAligned(m))
                {
                    sx = axisCoordinate(m.m[0], m.m[2], x);
                    sy = axisCoordinate(m.m[4], m.m[5], y);
                    ok = ok && sx >= 0.0f && sy >= 0.0f && sx < w && sy < h;
                }
                else
                    ok = ok && sample(m, mask, x + 0.5f, y + 0.5f, w, h, sx, sy);
                if (letterbox && weights && ok)
                    weights[(b * grid + y / 16) * grid + x / 16] += 1.0f / 256.0f;
                if (packed && kind == 2)
                    writePixel<2, true>(src, w, h, step, ch, b, x, y, dw, dh, metas[b], sx, sy, ok, out, nullptr);
                else if (packed)
                    writePixel<1, true>(src, w, h, step, ch, b, x, y, dw, dh, metas[b], sx, sy, ok, out, nullptr);
                else if (kind == 1)
                    writePixel<1, false>(src, w, h, step, ch, b, x, y, dw, dh, metas[b], sx, sy, ok, out, nullptr);
                else
                    writePixel<0, false>(src, w, h, step, ch, b, x, y, dw, dh, metas[b], sx, sy, ok, out, nullptr);
            }
        if (!letterbox && weights)
        {
            for (int i = 0; i < grid * grid; ++i)
                weights[b * grid * grid + i] = patchCoverage(metas[b], mask, w, h, dw, dh, grid, i);
        }
    }
}

void cropDirect(const uint8_t *src, int w, int h, int step, int ch, const Meta *m, const uint8_t *mask, int n, int dw,
                int dh, void *out, int kind, bool packed, int grid, float *weights, bool letterbox, cudaStream_t s)
{
    dim3 tiles((dw + 15) / 16, (dh + 15) / 16, n);
    if (packed)
    {
        if (kind == 2)
            tileCrop<2, true>
                <<<tiles, 256, 0, s>>>(src, w, h, step, ch, m, mask, dw, dh, out, letterbox ? weights : nullptr, nullptr);
        else
            tileCrop<1, true>
                <<<tiles, 256, 0, s>>>(src, w, h, step, ch, m, mask, dw, dh, out, letterbox ? weights : nullptr, nullptr);
    }
    else if (kind == 1)
    {
        tileCrop<1, false>
            <<<tiles, 256, 0, s>>>(src, w, h, step, ch, m, mask, dw, dh, out, letterbox ? weights : nullptr, nullptr);
    }
    else
    {
        tileCrop<0, false>
            <<<tiles, 256, 0, s>>>(src, w, h, step, ch, m, mask, dw, dh, out, letterbox ? weights : nullptr, nullptr);
    }
    if (!letterbox && weights)
        coverageKernel<<<dim3((grid * grid + 255) / 256, n), 256, 0, s>>>(m, mask, w, h, dw, dh, grid, weights);
}

void localInputHost(const uint8_t *src, int iw, int ih, size_t pitch, int ch, const Meta *ms, const uint8_t *poly,
                    const CropTile *tiles, int b, int width, void *input, bool fp8, float *mask)
{
    const int gw = width / 16;
    std::fill_n(mask, b * 3 * gw, 0.0f);
    for (int bi = 0; bi < b; ++bi)
    {
        const CropTile tile = tiles[bi];
        const Meta    &m    = ms[tile.roi];
        const LocalMap map(m, tile, width);
        for (int by = 0; by < 3; ++by)
            for (int bx = 0; bx < gw; ++bx)
            {
                int hits = 0;
                for (int t = 0; t < 256; ++t)
                {
                    int   x  = bx * 16 + t % 16;
                    int   y  = by * 16 + t / 16;
                    float u  = map.left + (x + 0.5f) / map.scale;
                    float v  = map.top + (y + 0.5f) / map.scale;
                    float sx = 0.0f, sy = 0.0f;
                    bool  ok = u >= map.origin && u < map.origin + map.len && v >= 0.0f && v < map.minor
                           && sample(m, poly, (map.vert ? v : u) / map.rw, (map.vert ? u : v) / map.rh, iw, ih, sx,
                                     sy);
                    if (ok)
                        ok = sx < iw - 0.5f && sy < ih - 0.5f;
                    hits += ok ? 1 : 0;
                    if (fp8)
                        writeLocalPixel<true>(src, iw, ih, pitch, ch, m, tile, map, width, bi, bx, by, t, x, y, sx, sy,
                                              ok, input);
                    else
                        writeLocalPixel<false>(src, iw, ih, pitch, ch, m, tile, map, width, bi, bx, by, t, x, y, sx,
                                               sy, ok, input);
                }
                mask[(bi * 3 + by) * gw + bx] = hits / 256.0f;
            }
    }
}

void localInput(const uint8_t *src, int iw, int ih, int pitch, int ch, const Meta *ms, const uint8_t *poly,
                const CropTile *tiles, int b, int width, void *input, bool fp8, float *mask, cudaStream_t s)
{
    if (fp8)
        cropTileInput<true>
            <<<dim3(width / 16, 3, b), 256, 0, s>>>(src, iw, ih, pitch, ch, ms, poly, tiles, width, input, mask);
    else
        cropTileInput<false>
            <<<dim3(width / 16, 3, b), 256, 0, s>>>(src, iw, ih, pitch, ch, ms, poly, tiles, width, input, mask);
}

void localPool(const float *cls, const float *p, const float *mask, const Meta *ms, const CropTile *tiles, int b,
               int width, int d, float *acc, cudaStream_t s)
{
    cropTilePool<<<dim3(17, b), 128, d * sizeof(float), s>>>(cls, p, mask, ms, tiles, width, d, acc);
}

void localFinish(const float *acc, int n, int d, Vectors out, cudaStream_t s)
{
    finishTilePool<<<dim3(17, n), 128, 0, s>>>(acc, d, out);
}

void tokensJoin(const void *patches, const void *special, const int2 *segments, int tiles, int d, void *hidden,
                cudaStream_t s)
{
    joinRows<<<dim3(77, tiles), 128, 0, s>>>(static_cast<const __half *>(patches),
                                             static_cast<const __half *>(special), segments, d,
                                             static_cast<__half *>(hidden));
}

void tokensSplit(const void *hidden, const int2 *segments, int tiles, int d, const float *norm, float eps, float *cls,
                 float *patch, cudaStream_t s)
{
    splitRows<<<dim3(77, tiles), 128, 0, s>>>(static_cast<const __half *>(hidden), segments, d, norm, eps, cls, patch);
}

} // namespace irt::features::patch
