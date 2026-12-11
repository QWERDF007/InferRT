#include "Fp8Block.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_generic.h>
#include <cutlass/gemm/device/gemm.h>

#include <type_traits>

namespace irt::features::patch {
namespace {

using F8 = cutlass::float_e4m3_t;
using H  = cutlass::half_t;

#include "Fp8GemmTypes.cuh"

size_t align256(size_t n) noexcept
{
    return (n + 255u) & ~size_t(255);
}

constexpr float kActLimit  = 16.0f;
constexpr float kGeluLimit = 8.0f;

__device__ __forceinline__ F8 activation(float x)
{
    return F8(fminf(kActLimit, fmaxf(-kActLimit, x)));
}

template<int C, bool Skip>
__global__ void norm(int m, const __half *x, const __half *residual, const float *bias, const float *lambda,
                     const float *gamma, const float *beta, __half *sum_out, F8 *out, float inv, float eps)
{
    int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= m)
        return;
    float v[C / 32], mean = 0.0f, var = 0.0f;
#pragma unroll
    for (int j = 0; j < C / 32; ++j)
    {
        int   i = j * 32 + lane, at = r * C + i;
        float z = __half2float(x[at]);
        if (Skip)
        {
            z           = __half2float(__float2half_rn(__half2float(residual[at]) + (z + bias[i]) * lambda[i]));
            sum_out[at] = __float2half_rn(z);
        }
        v[j] = z;
        mean += z;
    }
    for (int k = 16; k; k /= 2) mean += __shfl_xor_sync(~0u, mean, k);
    mean /= C;
    for (float z : v) var += (z - mean) * (z - mean);
    for (int k = 16; k; k /= 2) var += __shfl_xor_sync(~0u, var, k);
    float stdinv = rsqrtf(var / C + eps);
    for (int j = 0; j < C / 32; ++j)
    {
        int i          = j * 32 + lane;
        out[r * C + i] = activation(((v[j] - mean) * stdinv * gamma[i] + beta[i]) * inv);
    }
}

__global__ void residual(int n, int c, const __half *x, const __half *r, const float *bias, const float *gain,
                         __half *dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2half_rn(__half2float(r[i]) + (__half2float(x[i]) + bias[i % c]) * gain[i % c]);
}

#include "Fp8Attention.cuh"

using Acc = H;

template<class Product>
int gemTile(int m, int n, int k, const F8 *a, const F8 *w, H *y, float scale, cudaStream_t s)
{
    typename Product::Arguments args({m, n, k}, {a, k}, {w, k}, {y, n}, {y, n}, {scale, 0.0f});
    return int(Product()(args, nullptr, s));
}

int gem(int m, int n, int k, const F8 *a, const F8 *w, H *y, float scale, cudaStream_t s)
{
    if (m < 640)
        return gemTile<GemmHalf<Acc, 32, 64, 64, 16, 32>>(m, n, k, a, w, y, scale, s);
    return gemTile<GemmHalf<Acc, 128, 128, 64, 64, 32, 3, 4>>(m, n, k, a, w, y, scale, s);
}

template<class Up>
int expand(int m, int c, const F8 *x, const F8 *w, const F8 *b, F8 *y, const float *a, cudaStream_t s)
{
    typename Up::EpilogueOutputOp::Params ep(a[4] * a[5], a[8]);
    ep.outputInverse = 1.0f / a[6];
    ep.limit         = kGeluLimit;
    ep.fast          = 0;
    typename Up::Arguments args({m, 4 * c, c}, {x, c}, {w, c}, {b, 0}, {y, 4 * c}, ep);
    return int(Up()(args, nullptr, s));
}

template<bool Skip>
void launchNorm(int m, int c, const __half *src, const __half *base, const float *bias, const float *gain,
                const float *gamma, const float *beta, __half *sum_out, F8 *out, float inv, float eps, cudaStream_t s)
{
    if (c == 384)
        norm<384, Skip><<<(m + 3) / 4, 128, 0, s>>>(m, src, base, bias, gain, gamma, beta, sum_out, out, inv, eps);
    else
        norm<768, Skip><<<(m + 3) / 4, 128, 0, s>>>(m, src, base, bias, gain, gamma, beta, sum_out, out, inv, eps);
}

int runBlockRows(const Fp8BlockParams &p, int b, int seq, int m, int c, void const *const *in, void *y, void *ws,
                 cudaStream_t s, const int2 *segments, int n32, int n64)
{
    const auto  *x   = static_cast<const __half *>(in[0]);
    const auto  *co  = static_cast<const __half *>(in[1]);
    const auto  *si  = static_cast<const __half *>(in[2]);
    const auto  *w   = static_cast<const F8 *>(in[3]);
    const auto  *f   = static_cast<const float *>(in[4]);
    auto        *z   = static_cast<F8 *>(ws);
    auto        *tmp = reinterpret_cast<__half *>(z + align256(size_t(m) * c * 4));
    auto        *res = reinterpret_cast<__half *>(reinterpret_cast<char *>(tmp) + align256(size_t(m) * c * 6));
    const float *a   = p.a;

    launchNorm<false>(m, c, x, nullptr, nullptr, nullptr, f, f + c, nullptr, z, 1.0f / a[0], a[9], s);
    if (gem(m, 3 * c, c, z, w, reinterpret_cast<H *>(tmp), a[0] * a[1], s))
        return 1;
    if (segments)
    {
        if (n32)
            attn<<<n32 * (c / 64), 256, 0, s>>>(c, 0, tmp, f + 2 * c, co, si, z, 1.0f / a[2], segments);
        if (n64)
            attnRect<64><<<n64 * (c / 64), 256, 0, s>>>(c, 0, tmp, f + 2 * c, co, si, z, 1.0f / a[2], segments + n32);
        if (b > n32 + n64)
            attnRect<96><<<(b - n32 - n64) * (c / 64), 256, 0, s>>>(c, 0, tmp, f + 2 * c, co, si, z, 1.0f / a[2],
                                                                    segments + n32 + n64);
    }
    else if (seq <= 32)
        attn<<<b * (c / 64), 256, 0, s>>>(c, seq, tmp, f + 2 * c, co, si, z, 1.0f / a[2]);
    else if (seq <= 64)
        attnRect<64><<<b * (c / 64), 256, 0, s>>>(c, seq, tmp, f + 2 * c, co, si, z, 1.0f / a[2]);
    else
        attnRect<96><<<b * (c / 64), 256, 0, s>>>(c, seq, tmp, f + 2 * c, co, si, z, 1.0f / a[2]);

    if (gem(m, c, c, z, w + 3 * size_t(c) * c, reinterpret_cast<H *>(tmp), a[2] * a[3], s))
        return 2;
    launchNorm<true>(m, c, tmp, x, f + 5 * c, f + 6 * c, f + 7 * c, f + 8 * c, res, z, 1.0f / a[4], a[10], s);

    auto *up  = reinterpret_cast<F8 *>(tmp);
    auto *uw  = w + 4 * size_t(c) * c;
    auto *ub  = w + 12 * size_t(c) * c;
    int   err = !segments && m >= 1024 && c == 384 ? expand<GemmGeluFp8<Acc, 128, 128, 64, 64, 32>>(m, c, z, uw, ub, up, a, s)
              : !segments && m <= 128 && c == 384  ? expand<GemmGeluFp8<Acc, 32, 64, 64, 16, 32>>(m, c, z, uw, ub, up, a, s)
                                                   : expand<GemmGeluFp8<Acc, 64, 64, 64, 32, 32>>(m, c, z, uw, ub, up, a, s);
    if (err)
        return 3;

    auto *down = w + 8 * size_t(c) * c;
    if ((!segments && m >= 1024 && m <= 1536 && c == 384)
            ? gemTile<GemmHalf<Acc, 64, 128, 64, 32, 32, 4, 4>>(m, c, 4 * c, up, down, reinterpret_cast<H *>(z),
                                                                a[6] * a[7], s)
            : gem(m, c, 4 * c, up, down, reinterpret_cast<H *>(z), a[6] * a[7], s))
        return 4;

    residual<<<(m * c + 255) / 256, 256, 0, s>>>(m * c, c, reinterpret_cast<const __half *>(z), res, f + 9 * c,
                                                 f + 10 * c, static_cast<__half *>(y));
    return int(cudaPeekAtLastError());
}

} // namespace

bool fp8FusedSupported() noexcept
{
    return true;
}

size_t fp8BlockScratchBytes(int rows, int dim) noexcept
{
    return align256(size_t(rows) * dim * 4) + align256(size_t(rows) * dim * 6) + align256(size_t(rows) * dim * 2);
}

int runFp8Block(const Fp8BlockParams &params, int batch, int seq, int dim, void const *const *inputs, void *output,
                void *workspace, cudaStream_t stream)
{
    if (!(dim == 384 || dim == 768) || seq < 6 || seq > 77 || batch < 1 || batch > 50)
        return -1;
    return runBlockRows(params, batch, seq, batch * seq, dim, inputs, output, workspace, stream, nullptr, 0, 0);
}

int runFp8LocalRows(const Fp8BlockParams &params, int tiles, int rows, int dim, void const *const *inputs, void *output,
                    void *workspace, cudaStream_t stream, const int2 *segments, int n32, int n64)
{
    if (!(dim == 384 || dim == 768) || !segments || tiles < 1 || rows < tiles * 14 || rows > tiles * 77 || n32 < 0
        || n64 < 0 || n32 + n64 > tiles)
        return -1;
    return runBlockRows(params, tiles, 0, rows, dim, inputs, output, workspace, stream, segments, n32, n64);
}

int runFp8Patch(float scale, int rows, int dim, void const *const *inputs, void *output, cudaStream_t stream)
{
    using Patch = GemmHalf<float, 64, 128, 64, 32, 64>;
    Patch::Arguments args({rows, dim, 768}, {static_cast<const F8 *>(inputs[0]), 768},
                          {static_cast<const F8 *>(inputs[1]), 768}, {static_cast<const H *>(inputs[2]), 0},
                          {static_cast<H *>(output), dim}, {scale, 1.0f});
    return int(Patch()(args, nullptr, stream));
}

} // namespace irt::features::patch
