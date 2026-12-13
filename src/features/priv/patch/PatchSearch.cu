#include "Vectors.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cfloat>
#include <climits>

namespace irt::features::patch {
namespace {

__device__ __forceinline__ float rd(const void *p, size_t i, bool fp8)
{
    return fp8 ? float(static_cast<const __nv_fp8_e4m3 *>(p)[i]) * (1.0f / 256.0f)
               : __half2float(static_cast<const __half *>(p)[i]);
}

__device__ __forceinline__ void wr(void *p, size_t i, float x, bool fp8)
{
    if (fp8)
        static_cast<__nv_fp8_e4m3 *>(p)[i] = __nv_fp8_e4m3(x * 256.0f);
    else
        static_cast<__half *>(p)[i] = __float2half(x);
}

__global__ void castHalfToFloatKernel(const __half *src, float *dst, size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __half2float(src[i]);
}

__global__ void poolLow(const float *cls, const float *tokens, const float *weights, int grid, int d, int g, Vectors out)
{
    extern __shared__ float vec[];
    __shared__ float        sums[128], mass;
    int                     t = threadIdx.x, b = blockIdx.y, j = int(blockIdx.x) - 1;
    bool                    global = j < 0, use_cls = global && cls;
    int                     r0 = 0, c0 = 0, r1 = grid, c1 = grid;
    if (!global)
    {
        r0 = j / g * grid / g;
        c0 = j % g * grid / g;
        r1 = ((j / g + 1) * grid + g - 1) / g;
        c1 = ((j % g + 1) * grid + g - 1) / g;
    }
    if (!t)
    {
        float v = 0.0f;
        if (!use_cls)
            for (int y = r0; y < r1; ++y)
                for (int x = c0; x < c1; ++x) v += weights[(b * grid + y) * grid + x];
        mass = v;
    }
    __syncthreads();
    bool  ok  = global || mass > 0.05f * (r1 - r0) * (c1 - c0);
    float sum = 0.0f;
    for (int i = t; i < d; i += 128)
    {
        float v = 0.0f;
        if (use_cls)
            v = cls[b * d + i];
        else if (ok)
            for (int y = r0; y < r1; ++y)
                for (int x = c0; x < c1; ++x)
                {
                    int a = (b * grid + y) * grid + x;
                    v += tokens[size_t(a) * d + i] * ((global && mass <= 1e-6f) ? 1.0f : weights[a]);
                }
        vec[i] = v;
        sum += v * v;
    }
    sums[t] = sum;
    __syncthreads();
    for (int a = 64; a; a /= 2)
    {
        if (t < a)
            sums[t] += sums[t + a];
        __syncthreads();
    }
    const float  inv = rsqrtf(fmaxf(sums[0], 1e-24f));
    const size_t row = global ? size_t(b) : size_t(b) * out.cells + j;
    for (int i = t; i < out.stride; i += 128)
        wr(global ? out.cls : out.patch, row * out.stride + i, i < d ? vec[i] * inv : 0.0f, out.fp8);
    if (!global && !t)
        out.valid[row] = ok ? 1 : 0;
}

__global__ void inverseNormKernel(Vectors q, float *out)
{
    int   b  = blockIdx.x, t = threadIdx.x;
    float ss = 0.0f;
    for (int i = t; i < q.stride; i += 32)
    {
        const float x = rd(q.cls, size_t(b) * q.stride + i, true);
        ss += x * x;
    }
    for (int i = 16; i; i /= 2) ss += __shfl_down_sync(0xffffffffu, ss, i);
    if (!t)
        out[b] = rsqrtf(fmaxf(ss, 1e-24f));
}

__global__ void mergeK(const float *a, int ld, const float *bank_norm, const float *query_norm, int rows, int offset,
                       int k, float *best, int *idx, bool first)
{
    int              b = blockIdx.x, t = threadIdx.x;
    __shared__ float sc[128];
    __shared__ int   id[128];
    __shared__ float prev;
    __shared__ int   pid;
    if (!t)
    {
        prev = FLT_MAX;
        pid  = -1;
    }
    __syncthreads();
    __shared__ float keep[50];
    __shared__ int   keys[50];
    for (int m = 0; m < k; ++m)
    {
        float v = -FLT_MAX;
        int   j = INT_MAX;
        for (int i = t; i < rows + (first ? 0 : k); i += 128)
        {
            float z = i < rows ? a[size_t(b) * ld + i] : best[size_t(b) * k + i - rows];
            if (bank_norm && i < rows)
                z *= bank_norm[i] * query_norm[b];
            const int q = i < rows ? i + offset : idx[size_t(b) * k + i - rows];
            if (q >= 0 && isfinite(z) && (z < prev || (z == prev && q > pid)) && (z > v || (z == v && q < j)))
            {
                v = z;
                j = q;
            }
        }
        sc[t] = v;
        id[t] = j;
        __syncthreads();
        for (int h = 64; h; h /= 2)
        {
            if (t < h && (sc[t + h] > sc[t] || (sc[t + h] == sc[t] && id[t + h] < id[t])))
            {
                sc[t] = sc[t + h];
                id[t] = id[t + h];
            }
            __syncthreads();
        }
        if (!t)
        {
            prev    = sc[0];
            pid     = id[0];
            keep[m] = prev;
            keys[m] = pid == INT_MAX ? -1 : pid;
        }
        __syncthreads();
    }
    if (t < k)
    {
        best[size_t(b) * k + t] = keep[t];
        idx[size_t(b) * k + t]  = keys[t];
    }
}

template<int Items>
__global__ void sortTile(const float *scores, int rows, int k, float *best, int *ids)
{
    using Sort = cub::BlockRadixSort<float, 128, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    float                                 keys[Items];
    int                                   values[Items];
    for (int j = 0; j < Items; ++j)
    {
        const int i = threadIdx.x * Items + j;
        const float score = i < rows ? scores[size_t(blockIdx.x) * rows + i] : -CUDART_INF_F;
        values[j] = isfinite(score) ? i : -1;
        keys[j]   = isfinite(score) ? score : -CUDART_INF_F;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys, values);
    if (threadIdx.x < k)
    {
        const int at = blockIdx.x * k + threadIdx.x;
        ids[at]      = values[0];
        best[at]     = keys[0];
    }
}

__global__ void smallClassCls(Vectors q, Vectors lib, int d, int first, int count, int k, int *ids, const float *inverse)
{
    int              b = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    __shared__ float score[32], query_inv;
    if (q.fp8 && !warp)
    {
        float s = 0.0f;
        for (int j = lane; j < d; j += 32)
        {
            const float x = rd(q.cls, size_t(b) * q.stride + j, true);
            s += x * x;
        }
        for (int a = 16; a; a /= 2) s += __shfl_down_sync(~0u, s, a);
        if (!lane)
            query_inv = rsqrtf(fmaxf(s, 1e-24f));
    }
    __syncthreads();
    for (int j = warp; j < count; j += 8)
    {
        float dot = 0.0f;
        for (int i = lane; i < d; i += 32)
            dot += rd(q.cls, size_t(b) * q.stride + i, q.fp8) * rd(lib.cls, size_t(first + j) * lib.stride + i, q.fp8);
        for (int a = 16; a; a /= 2) dot += __shfl_down_sync(~0u, dot, a);
        if (!lane)
            score[j] = q.fp8 ? dot * (inverse[first + j] * query_inv) : dot;
    }
    __syncthreads();
    if (warp)
        return;
    float v = lane < count && isfinite(score[lane]) ? score[lane] : -CUDART_INF_F;
    for (int j = 0; j < k; ++j)
    {
        float mx = v;
        for (int a = 16; a; a /= 2) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, a));
        const int win = __ffs(__ballot_sync(~0u, v == mx)) - 1;
        if (!lane)
            ids[b * k + j] = isfinite(mx) ? first + win : -1;
        if (lane == win)
            v = -CUDART_INF_F;
    }
}

__device__ float warpDot(const void *a, const void *b, size_t ia, size_t ib, int d, bool fp8)
{
    float dot = 0.0f, aa = 0.0f, bb = 0.0f;
    for (int x = threadIdx.x % 32; x < d; x += 32)
    {
        const float u = rd(a, ia + x, fp8);
        const float v = rd(b, ib + x, fp8);
        dot += u * v;
        if (fp8)
        {
            aa += u * u;
            bb += v * v;
        }
    }
    for (int n = 16; n; n /= 2)
    {
        dot += __shfl_down_sync(0xffffffffu, dot, n);
        if (fp8)
        {
            aa += __shfl_down_sync(0xffffffffu, aa, n);
            bb += __shfl_down_sync(0xffffffffu, bb, n);
        }
    }
    return fp8 ? dot * rsqrtf(fmaxf(aa * bb, 1e-24f)) : dot;
}

__global__ void fineK(Vectors q, Vectors bank, int d, int g, int k, const int *ids, const float *coarse, int first,
                      float alpha, float shape_weight, Hit *res)
{
    int              t = threadIdx.x, b = blockIdx.y, h = blockIdx.x, id = ids ? ids[b * k + h] : first + h;
    if (id < 0)
    {
        if (!t)
            res[size_t(b) * k + h] = {-1, -CUDART_INF_F};
        return;
    }
    __shared__ float v[196];
    int              cells = g * g;
    for (int j = t / 32; j < cells; j += 4)
    {
        float best = -2.0f;
        int   y = j / g, x = j % g;
        if (q.valid[size_t(b) * cells + j])
            for (int r = max(0, y - 1); r <= min(g - 1, y + 1); ++r)
                for (int c = max(0, x - 1); c <= min(g - 1, x + 1); ++c)
                {
                    const size_t f = size_t(id) * cells + r * g + c;
                    if (bank.valid[f])
                        best = fmaxf(best, warpDot(q.patch, bank.patch, (size_t(b) * cells + j) * q.stride,
                                                   f * bank.stride, d, q.fp8));
                }
        if (t % 32 == 0)
            v[j] = best;
    }
    __syncthreads();
    float fallback = 0.0f;
    if (t < 32)
        fallback = coarse ? coarse[b * k + h]
                          : warpDot(q.cls, bank.cls, size_t(b) * q.stride, size_t(id) * bank.stride, d, q.fp8);
    if (!t)
    {
        float sum = 0.0f;
        int   n   = 0;
        for (int j = 0; j < cells; ++j)
            if (v[j] > -2.0f)
            {
                sum += v[j];
                v[n++] = v[j];
            }
        float score = fallback;
        if (n)
        {
            float     worst = 0.0f;
            const int z     = (n + 3) / 4;
            for (int j = 0; j < z; ++j)
            {
                int l = j;
                for (int i = j + 1; i < n; ++i)
                    if (v[i] < v[l])
                        l = i;
                worst += v[l];
                v[l] = v[j];
            }
            score = (1.0f - alpha) * sum / n + alpha * worst / z;
        }
        if (shape_weight > 0.0f && q.area && bank.area)
        {
            int overlap = 0, total = 0;
            for (int j = 0; j < cells; ++j)
            {
                const int a = q.area[size_t(b) * cells + j];
                const int c = bank.area[size_t(id) * cells + j];
                overlap += min(a, c);
                total += max(a, c);
            }
            score *= (1.0f - shape_weight) + shape_weight * float(overlap) / float(max(total, 1));
        }
        res[size_t(b) * k + h] = isfinite(fallback) && isfinite(score) ? Hit{id, score} : Hit{-1, -CUDART_INF_F};
    }
}

__global__ void selectRanks(const Hit *pairs, int k, int take, Hit *results)
{
    const int i = threadIdx.x, b = blockIdx.x;
    if (i >= k)
        return;
    const Hit *row  = pairs + b * k;
    Hit        hit  = row[i];
    int        rank = 0;
    for (int j = 0; j < k; ++j)
        // Missing candidates share a sentinel. Give each its own output slot.
        if (row[j].score > hit.score ||
            (row[j].score == hit.score && (row[j].id < hit.id || (row[j].id == hit.id && j < i))))
        {
            if (++rank >= take)
                return;
        }
    hit.score                = fminf(1.0f, fmaxf(0.0f, hit.score));
    results[b * take + rank] = hit;
}

} // namespace

void halfToFloat(const void *src, float *dst, size_t count, cudaStream_t stream)
{
    if (count == 0)
        return;
    castHalfToFloatKernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(static_cast<const __half *>(src), dst,
                                                                              count);
}

void poolNative(const float *cls, const float *patch, const float *weights, int n, int grid, int d, int g, Vectors out,
                cudaStream_t stream)
{
    poolLow<<<dim3(1 + g * g, n), 128, size_t(d) * sizeof(float), stream>>>(cls, patch, weights, grid, d, g, out);
}

void fp8InverseNorm(Vectors q, int n, float *out, cudaStream_t stream)
{
    if (n > 0)
        inverseNormKernel<<<n, 32, 0, stream>>>(q, out);
}

void smallCandidates(Vectors q, Vectors lib, int n, int d, int first, int count, int k, int *ids, const float *inverse,
                     cudaStream_t stream)
{
    smallClassCls<<<n, 256, 0, stream>>>(q, lib, d, first, count, k, ids, inverse);
}

void mergeCandidates(const float *scores, int ld, const float *bankNorm, const float *queryNorm, int n, int rows,
                     int offset, int k, float *best, int *idx, bool first, cudaStream_t stream)
{
    if (first && k >= 16 && rows >= k && rows <= 4096 && ld == rows && !bankNorm && offset == 0)
    {
        if (rows <= 2048)
            sortTile<16><<<n, 128, 0, stream>>>(scores, rows, k, best, idx);
        else
            sortTile<32><<<n, 128, 0, stream>>>(scores, rows, k, best, idx);
        return;
    }
    mergeK<<<n, 128, 0, stream>>>(scores, ld, bankNorm, queryNorm, rows, offset, k, best, idx, first);
}

void rankPatches(Vectors q, Vectors bank, int n, int dim, int g, int k, const int *ids, const float *coarse, int first,
                 float detail, float shapeWeight, Hit *pairs, cudaStream_t stream)
{
    fineK<<<dim3(k, n), 128, 0, stream>>>(q, bank, dim, g, k, ids, coarse, first, detail, shapeWeight, pairs);
}

void selectRanked(const Hit *pairs, int n, int k, int take, Hit *results, cudaStream_t stream)
{
    selectRanks<<<n, 64, 0, stream>>>(pairs, k, take, results);
}

} // namespace irt::features::patch
