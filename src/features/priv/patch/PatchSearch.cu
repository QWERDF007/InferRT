#include "Vectors.cuh"

#include <cuda_fp16.h>

#include <cub/block/block_radix_sort.cuh>

#include <cfloat>

namespace irt::features::patch {
__device__ float rd(const void *p, size_t i)
{
    return __half2float(static_cast<const __half *>(p)[i]);
}

__global__ void poolLow(const float *cls, const float *tokens, const float *weights, int grid, int d, int g,
                        Vectors out)
{
    extern __shared__ float vec[];
    __shared__ float        sums[128], mass;
    int                     t = threadIdx.x, b = blockIdx.y, j = int(blockIdx.x) - 1;
    bool                    global = j < 0, useCls = global && cls;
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
        float v = 0;
        if (!useCls)
            for (int y = r0; y < r1; y++)
                for (int x = c0; x < c1; x++) v += weights[(b * grid + y) * grid + x];
        mass = v;
    }
    __syncthreads();
    bool  ok  = global || mass > .05f * (r1 - r0) * (c1 - c0);
    float sum = 0;
    for (int i = t; i < d; i += 128)
    {
        float v = 0;
        if (useCls)
            v = cls[b * d + i];
        else if (ok)
            for (int y = r0; y < r1; y++)
                for (int x = c0; x < c1; x++)
                {
                    int a = (b * grid + y) * grid + x;
                    v += tokens[a * d + i] * ((global && mass <= 1e-6f) ? 1 : weights[a]);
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
    float  inv = rsqrtf(fmaxf(sums[0], 1e-24f));
    size_t row = global ? b : size_t(b) * out.cells + j;
    for (int i = t; i < out.stride; i += 128)
        static_cast<__half *>(global ? out.cls : out.patch)[row * out.stride + i]
            = __float2half(i < d ? vec[i] * inv : 0);
    if (!global && !t)
        out.valid[row] = ok;
}

void poolNative(const float *c, const float *p, const float *w, int n, int grid, int d, int g, Vectors out,
                cudaStream_t s)
{
    poolLow<<<dim3(1 + g * g, n), 128, d * 4, s>>>(c, p, w, grid, d, g, out);
}

__global__ void mergeK(const float *a, int ld, const int *ids, int rows, int offset, int k, float *best, int *idx,
                       bool first)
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
    for (int m = 0; m < k; m++)
    {
        float v = -FLT_MAX;
        int   j = INT_MAX;
        for (int i = t; i < rows + (first ? 0 : k); i += 128)
        {
            float z = i < rows ? a[b * ld + i] : best[b * k + i - rows];
            int   q = i < rows ? (ids ? ids[b * ld + i] : i) + offset : idx[b * k + i - rows];
            if (q >= 0 && (z < prev || (z == prev && q > pid)) && (z > v || (z == v && q < j)))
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
        best[b * k + t] = keep[t];
        idx[b * k + t]  = keys[t];
    }
}

// A single radix pass over a tile avoids rescanning every gallery row for each of 50 ranks.
template<int Items>
__global__ void sortTile(const float *scores, int rows, int k, float *best, int *ids)
{
    using Sort = cub::BlockRadixSort<float, 128, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    float                                 keys[Items];
    int                                   values[Items];
    for (int j = 0; j < Items; ++j)
    {
        int i     = threadIdx.x * Items + j;
        values[j] = i;
        keys[j]   = i < rows ? scores[size_t(blockIdx.x) * rows + i] : -FLT_MAX;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys, values);
    if (threadIdx.x < k)
    {
        int at   = blockIdx.x * k + threadIdx.x;
        ids[at]  = values[0];
        best[at] = keys[0];
    }
}

void mergeCandidates(const float *a, int ld, const int *i, int n, int rows, int off, int k, float *b, int *j, bool f,
                     cudaStream_t s)
{
    if (f && k >= 16 && rows >= k && rows <= 4096 && i == nullptr && off == 0)
    {
        if (rows <= 2048)
            sortTile<16><<<n, 128, 0, s>>>(a, rows, k, b, j);
        else
            sortTile<32><<<n, 128, 0, s>>>(a, rows, k, b, j);
        return;
    }
    mergeK<<<n, 128, 0, s>>>(a, ld, i, rows, off, k, b, j, f);
}

__device__ float warpDot(const void *a, const void *b, size_t ia, size_t ib, int d)
{
    float v = 0;
    for (int x = threadIdx.x % 32; x < d; x += 32) v += rd(a, ia + x) * rd(b, ib + x);
    for (int n = 16; n; n /= 2) v += __shfl_down_sync(0xffffffff, v, n);
    return v;
}

__global__ void fineK(Vectors q, Vectors bank, int d, int g, int k, const int *ids, const float *coarse, int first,
                      float alpha, Hit *res)
{
    int              t = threadIdx.x, b = blockIdx.y, h = blockIdx.x, id = ids ? ids[b * k + h] : first + h;
    __shared__ float v[196];
    int              cells = g * g;
    for (int j = t / 32; j < cells; j += 4)
    {
        float best = -2;
        int   y = j / g, x = j % g;
        if (q.valid[b * cells + j])
            for (int r = max(0, y - 1); r <= min(g - 1, y + 1); r++)
                for (int c = max(0, x - 1); c <= min(g - 1, x + 1); c++)
                {
                    size_t f = size_t(id) * cells + r * g + c;
                    if (bank.valid[f])
                        best = fmaxf(
                            best, warpDot(q.patch, bank.patch, (size_t(b) * cells + j) * q.stride, f * bank.stride, d));
                }
        if (t % 32 == 0)
            v[j] = best;
    }
    __syncthreads();
    float fallback = 0;
    if (t < 32)
        fallback
            = coarse ? coarse[b * k + h] : warpDot(q.cls, bank.cls, size_t(b) * q.stride, size_t(id) * bank.stride, d);
    if (!t)
    {
        float sum = 0;
        int   n   = 0;
        for (int j = 0; j < cells; j++)
            if (v[j] > -2)
            {
                sum += v[j];
                v[n++] = v[j];
            }
        float score = fallback;
        if (n)
        {
            float worst = 0;
            int   z     = (n + 3) / 4;
            for (int j = 0; j < z; j++)
            {
                int l = j;
                for (int i = j + 1; i < n; i++)
                    if (v[i] < v[l])
                        l = i;
                worst += v[l];
                v[l] = v[j];
            }
            score = (1 - alpha) * sum / n + alpha * worst / z;
        }
        res[b * k + h] = {id, score};
    }
}

void rankPatches(Vectors q, Vectors b, int n, int d, int g, int k, const int *ids, const float *coarse, int first,
                 float a, Hit *r, cudaStream_t s)
{
    fineK<<<dim3(k, n), 128, 0, s>>>(q, b, d, g, k, ids, coarse, first, a, r);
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
        if (row[j].score > hit.score || (row[j].score == hit.score && row[j].id < hit.id))
        {
            if (++rank >= take)
                return;
        }
    hit.score                = fminf(1.f, fmaxf(0.f, hit.score));
    results[b * take + rank] = hit;
}

void selectRanked(const Hit *pairs, int n, int k, int take, Hit *results, cudaStream_t stream)
{
    selectRanks<<<n, 64, 0, stream>>>(pairs, k, take, results);
}
} // namespace irt::features::patch
