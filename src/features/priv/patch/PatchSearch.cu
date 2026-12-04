#include "Vectors.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cfloat>

namespace irt::features::patch {
__device__ float rd(const void *p, size_t i, bool f8)
{
    return f8 ? float(static_cast<const __nv_fp8_e4m3 *>(p)[i]) * (1.f / 256)
              : __half2float(static_cast<const __half *>(p)[i]);
}

__device__ void wr(void *p, size_t i, float x, bool f8)
{
    if (f8)
        static_cast<__nv_fp8_e4m3 *>(p)[i] = __nv_fp8_e4m3(x * 256);
    else
        static_cast<__half *>(p)[i] = __float2half(x);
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
        wr(global ? out.cls : out.patch, row * out.stride + i, i < d ? vec[i] * inv : 0, out.fp8);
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

void mergeCandidates(const float *a, int ld, const int *i, int n, int rows, int off, int k, float *b, int *j, bool f,
                     cudaStream_t s)
{
    mergeK<<<n, 128, 0, s>>>(a, ld, i, rows, off, k, b, j, f);
}

__device__ float warpDot(const void *a, const void *b, size_t ia, size_t ib, int d, bool f8)
{
    float v = 0;
    for (int x = threadIdx.x % 32; x < d; x += 32) v += rd(a, ia + x, f8) * rd(b, ib + x, f8);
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
                        best = fmaxf(best, warpDot(q.patch, bank.patch, (size_t(b) * cells + j) * q.stride,
                                                   f * bank.stride, d, q.fp8));
                }
        if (t % 32 == 0)
            v[j] = best;
    }
    __syncthreads();
    float fallback = 0;
    if (t < 32)
        fallback = coarse ? coarse[b * k + h]
                          : warpDot(q.cls, bank.cls, size_t(b) * q.stride, size_t(id) * bank.stride, d, q.fp8);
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

__global__ void scoreRows(Vectors q, Vectors bank, int rows, int dim, float *out)
{
    int r = blockIdx.x * 4 + threadIdx.x / 32, i = blockIdx.y;
    if (r < rows)
    {
        float score = warpDot(q.cls, bank.cls, size_t(i) * q.stride, size_t(r) * bank.stride, dim, q.fp8);
        if (threadIdx.x % 32 == 0)
            out[size_t(i) * rows + r] = score;
    }
}

void coarseScores(Vectors q, Vectors bank, int n, int rows, int dim, float *out, cudaStream_t stream)
{
    scoreRows<<<dim3((rows + 3) / 4, n), 128, 0, stream>>>(q, bank, rows, dim, out);
}
} // namespace irt::features::patch
