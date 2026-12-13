#include "HalfEncoder.cuh"

#include "Crop.cuh"
#include "PatchBuffers.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace irt::features::patch {
namespace {

using H = __half;

__global__ void normH(int m, int c, const H *x, const float *f, H *y)
{
    int r = blockIdx.x * 4 + threadIdx.x / 32, t = threadIdx.x % 32;
    if (r >= m)
        return;
    float z[24], u = 0.0f, v = 0.0f;
    for (int i = 0; i < c / 32; ++i)
    {
        z[i] = __half2float(x[r * c + i * 32 + t]);
        u += z[i];
    }
    for (int k = 16; k; k /= 2) u += __shfl_xor_sync(~0u, u, k);
    u /= c;
    for (int i = 0; i < c / 32; ++i) v += (z[i] - u) * (z[i] - u);
    for (int k = 16; k; k /= 2) v += __shfl_xor_sync(~0u, v, k);
    v = rsqrtf(v / c + 1e-5f);
    for (int i = 0; i < c / 32; ++i)
    {
        int k        = i * 32 + t;
        y[r * c + k] = __float2half(((z[i] - u) * v) * f[k] + f[c + k]);
    }
}

template<int C>
__global__ void addNorm(int rows, const H *update, H *base, const float *bias, const float *gain, const float *norm,
                        H *out)
{
    int r = blockIdx.x * 4 + threadIdx.x / 32, t = threadIdx.x % 32;
    if (r >= rows)
        return;
    float z[C / 32], mean = 0.0f, var = 0.0f;
#pragma unroll
    for (int j = 0; j < C / 32; ++j)
    {
        int k   = j * 32 + t;
        int i   = r * C + k;
        H   a   = __float2half(__half2float(base[i]) + (__half2float(update[i]) + bias[k]) * gain[k]);
        base[i] = a;
        z[j]    = __half2float(a);
        mean += z[j];
    }
    for (int j = 16; j; j /= 2) mean += __shfl_xor_sync(~0u, mean, j);
    mean /= C;
#pragma unroll
    for (float a : z) var += (a - mean) * (a - mean);
    for (int j = 16; j; j /= 2) var += __shfl_xor_sync(~0u, var, j);
    float inv = rsqrtf(var / C + 1e-5f);
#pragma unroll
    for (int j = 0; j < C / 32; ++j)
    {
        int k          = j * 32 + t;
        out[r * C + k] = __float2half((z[j] - mean) * inv * norm[k] + norm[C + k]);
    }
}

__global__ void addH(int n, int c, const H *x, const H *res, const float *b, const float *scale, H *out)
{
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < n)
        out[j] = __float2half(__half2float(res[j]) + (__half2float(x[j]) + b[j % c]) * scale[j % c]);
}

__global__ void reduceAbsMaxKernel(const H *x, size_t n, float *peak)
{
    __shared__ float shared[256];
    float            mx = 0.0f;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        mx = fmaxf(mx, fabsf(__half2float(x[i])));
    shared[threadIdx.x] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
            shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0 && shared[0] > 0.0f)
        atomicMax(reinterpret_cast<int *>(peak), __float_as_int(shared[0]));
}

void launchAbsMax(const H *x, size_t n, float *peak, cudaStream_t s)
{
    if (n == 0)
        return;
    int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 256));
    reduceAbsMaxKernel<<<blocks, 256, 0, s>>>(x, n, peak);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ unsigned packPair(float a, float b)
{
    return unsigned(__half_as_ushort(__float2half_rn(a))) | (unsigned(__half_as_ushort(__float2half_rn(b))) << 16);
}

__device__ __forceinline__ void mmaHalf(float (&z)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned loadPair(const H *p)
{
    return *reinterpret_cast<const unsigned *>(p);
}
#endif

template<int N>
__global__ void segmentAttention(int c, const int2 *segs, const H *raw, const float *bias, const H *cs, const H *si,
                                 H *out, bool fixed_rope, const int *dynamic = nullptr)
{
    int b = blockIdx.y, hd = blockIdx.x * 64, t = threadIdx.x, warp = t / 32, lane = t % 32;
    if (dynamic)
    {
        int base = N == 32 ? 0 : N == 64 ? dynamic[1] : dynamic[1] + dynamic[2];
        int n    = N == 32 ? dynamic[1] : N == 64 ? dynamic[2] : dynamic[0] - base;
        if (b >= n)
            return;
        b += base;
    }
    int2 seg  = segs[b];
    int  seq  = seg.y;
    int  grid = (seq - 5) / 9;
    int  off  = fixed_rope ? 0 : 9 * (grid - 1) * grid / 2 * 64;
    __shared__ __align__(16) H Q[N][72], K[N][72], VT[64][N + 4];
    for (int i = t; i < N * 64; i += blockDim.x)
    {
        int   r = i / 64, d = i % 64;
        float q = 0.0f, k = 0.0f, v = 0.0f;
        if (r < seq)
        {
            int   j  = (seg.x + r) * 3 * c + hd;
            int   od = d ^ 32;
            float a  = r < 5 ? 1.0f : __half2float(cs[off + (r - 5) * 64 + d]);
            float z  = r < 5 ? 0.0f : __half2float(si[off + (r - 5) * 64 + d]) * (d < 32 ? -1 : 1);
            q = (__half2float(raw[j + d]) + bias[hd + d]) * a + (__half2float(raw[j + od]) + bias[hd + od]) * z;
            k = (__half2float(raw[j + c + d]) + bias[hd + c + d]) * a
              + (__half2float(raw[j + c + od]) + bias[hd + c + od]) * z;
            v = __half2float(raw[j + 2 * c + d]) + bias[hd + 2 * c + d];
        }
        Q[r][d]  = __float2half(q);
        K[r][d]  = __float2half(k);
        VT[d][r] = __float2half(v);
    }
    __syncthreads();
    if (warp * 16 >= seq)
        return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int   g = lane / 4, l = lane % 4;
    float probs[N / 8][4], mx[2] = {-1.e30f, -1.e30f}, den[2] = {0.0f, 0.0f};
    float accum[2][8] = {};
#    pragma unroll
    for (int n = 0; n < N / 8; ++n)
    {
        float zz[4] = {};
#    pragma unroll
        for (int q = 0; q < 64; q += 16)
        {
            const H *a = Q[warp * 16 + g] + q + 2 * l;
            const H *bptr = K[n * 8 + g] + q + 2 * l;
            mmaHalf(zz, loadPair(a), loadPair(a + 8 * 72), loadPair(a + 8), loadPair(a + 8 * 72 + 8), loadPair(bptr),
                    loadPair(bptr + 8));
        }
#    pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            probs[n][j] = (n * 8 + 2 * l + (j % 2) < seq) ? zz[j] : -1.e30f;
            mx[j / 2]   = fmaxf(mx[j / 2], probs[n][j]);
        }
    }
#    pragma unroll
    for (int r = 0; r < 2; ++r)
    {
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(~0u, mx[r], 2));
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(~0u, mx[r], 1));
    }
#    pragma unroll
    for (int n = 0; n < N / 8; ++n)
    {
#    pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            probs[n][j] = expf((probs[n][j] - mx[j / 2]) * 0.125f);
            accum[j / 2][(n % 4) * 2 + j % 2] += probs[n][j];
        }
    }
#    pragma unroll
    for (int r = 0; r < 2; ++r)
    {
#    pragma unroll
        for (int j = 0; j < 4; ++j) accum[r][j] += accum[r][j + 4];
        float a = accum[r][0] + accum[r][2], bsum = accum[r][1] + accum[r][3];
        a += __shfl_xor_sync(~0u, a, 2);
        bsum += __shfl_xor_sync(~0u, bsum, 2);
        a += __shfl_xor_sync(~0u, a, 1);
        bsum += __shfl_xor_sync(~0u, bsum, 1);
        den[r] = a + bsum;
    }
    unsigned pr[N / 8][2];
#    pragma unroll
    for (int n = 0; n < N / 8; ++n)
    {
#    pragma unroll
        for (int r = 0; r < 2; ++r)
            pr[n][r] = packPair(probs[n][2 * r] / den[r], probs[n][2 * r + 1] / den[r]);
    }
#    pragma unroll
    for (int d = 0; d < 64; d += 8)
    {
        float z[4] = {};
#    pragma unroll
        for (int k = 0; k < N / 16; ++k)
        {
            const H *bptr = VT[d + g] + k * 16 + 2 * l;
            mmaHalf(z, pr[2 * k][0], pr[2 * k][1], pr[2 * k + 1][0], pr[2 * k + 1][1], loadPair(bptr),
                    loadPair(bptr + 8));
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r)
        {
            int row = warp * 16 + g + 8 * r;
            if (row < seq)
                *reinterpret_cast<unsigned *>(out + (seg.x + row) * c + hd + d + 2 * l) = packPair(z[2 * r], z[2 * r + 1]);
        }
    }
#else
    __shared__ float s_scores[N / 16][N];
    for (int r = 0; r < 16; ++r)
    {
        const int row = warp * 16 + r;
        if (row >= seq)
            break;
        const float q0 = __half2float(Q[row][lane]);
        const float q1 = __half2float(Q[row][lane + 32]);
        for (int k = 0; k < seq; ++k)
        {
            float dot = q0 * __half2float(K[k][lane]) + q1 * __half2float(K[k][lane + 32]);
            for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor_sync(~0u, dot, offset);
            if (lane == 0)
                s_scores[warp][k] = dot * 0.125f;
        }
        __syncwarp();
        float mx = -1.e30f;
        for (int k = lane; k < seq; k += 32) mx = fmaxf(mx, s_scores[warp][k]);
        for (int offset = 16; offset > 0; offset >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, offset));
        float den = 0.0f;
        for (int k = lane; k < seq; k += 32)
        {
            const float p     = expf(s_scores[warp][k] - mx);
            s_scores[warp][k] = p;
            den += p;
        }
        for (int offset = 16; offset > 0; offset >>= 1) den += __shfl_xor_sync(~0u, den, offset);
        for (int k = lane; k < seq; k += 32) s_scores[warp][k] /= den;
        __syncwarp();
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int k = 0; k < seq; ++k)
        {
            const float p = s_scores[warp][k];
            acc0 += p * __half2float(VT[lane][k]);
            acc1 += p * __half2float(VT[lane + 32][k]);
        }
        out[(seg.x + row) * c + hd + lane]      = __float2half(acc0);
        out[(seg.x + row) * c + hd + lane + 32] = __float2half(acc1);
        __syncwarp();
    }
#endif
}

struct LtPlan
{
    cublasLtMatmulDesc_t   desc{};
    cublasLtMatrixLayout_t A{}, B{}, D{};
    cublasLtMatmulAlgo_t   algo{};

    ~LtPlan()
    {
        if (A)
            cublasLtMatrixLayoutDestroy(A);
        if (B)
            cublasLtMatrixLayoutDestroy(B);
        if (D)
            cublasLtMatrixLayoutDestroy(D);
        if (desc)
            cublasLtMatmulDescDestroy(desc);
    }
};

struct LtPreference
{
    cublasLtMatmulPreference_t value{};

    ~LtPreference()
    {
        if (value)
            cublasLtMatmulPreferenceDestroy(value);
    }
};

struct Projections
{
    cublasLtHandle_t                                              h{};
    PatchDeviceBuffer                                             ws;
    cudaStream_t                                                  s;
    std::map<std::tuple<int, int, int>, std::unique_ptr<LtPlan>> plans;

    explicit Projections(cudaStream_t stream)
        : s(stream)
    {
        checkBlas(cublasLtCreate(&h), "cublasLtCreate");
        try
        {
            ws.need(16ull << 20);
        }
        catch (...)
        {
            cublasLtDestroy(h);
            throw;
        }
    }

    void gem(const H *x, const H *w, H *y, int rows, int n, int k, const H *bias = nullptr)
    {
        auto key   = std::make_tuple(rows, n, k);
        auto found = plans.find(key);
        H    one = __float2half(1.0f), zero = __float2half(0.0f);
        if (found == plans.end())
        {
            auto  owned = std::make_unique<LtPlan>();
            auto &p     = *owned;
            checkBlas(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_16F, CUDA_R_16F));
            if (bias)
            {
                checkBlas(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                                         sizeof(bias)));
                cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_GELU_BIAS;
                checkBlas(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
            }
            cublasOperation_t op = CUBLAS_OP_N;
            checkBlas(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
            checkBlas(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_16F, n, k, n));
            checkBlas(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_16F, k, rows, k));
            checkBlas(cublasLtMatrixLayoutCreate(&p.D, CUDA_R_16F, n, rows, n));
            LtPreference scoped;
            auto        &pref = scoped.value;
            checkBlas(cublasLtMatmulPreferenceCreate(&pref));
            uint64_t size = 16ull << 20;
            checkBlas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &size,
                                                           sizeof(size)));
            cublasLtMatmulHeuristicResult_t hs[48];
            int                             nr = 0;
            checkBlas(cublasLtMatmulAlgoGetHeuristic(h, p.desc, p.A, p.B, p.D, p.D, pref, 48, hs, &nr));
            int z = 0;
            while (z < nr && hs[z].state != CUBLAS_STATUS_SUCCESS) ++z;
            if (z == nr)
                throw Exception(Status::ERROR_DEVICE, "No cuBLASLt FP16 heuristic plan");
            p.algo = hs[z].algo;
            if (plans.size() >= 512)
                plans.erase(plans.begin());
            found = plans.emplace(key, std::move(owned)).first;
        }
        auto &p = *found->second;
        if (bias)
            checkBlas(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        checkBlas(cublasLtMatmul(h, p.desc, &one, w, p.A, x, p.B, &zero, y, p.D, y, p.D, &p.algo, ws.data(),
                                 16ull << 20, s));
    }

    ~Projections()
    {
        plans.clear();
        if (h)
            cublasLtDestroy(h);
    }
};

void resNormLaunch(int rows, int c, const H *Z, H *X, const float *b, const float *g, const float *n, H *Y,
                   cudaStream_t s)
{
    if (c == 384)
        addNorm<384><<<(rows + 3) / 4, 128, 0, s>>>(rows, Z, X, b, g, n, Y);
    else
        addNorm<768><<<(rows + 3) / 4, 128, 0, s>>>(rows, Z, X, b, g, n, Y);
}

__global__ void patchBias(H *x, const H *b, int n, int c)
{
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] = __hadd(x[i], b[i % c]);
}

} // namespace

struct HalfEncoder
{
    int                c;
    cudaStream_t       s;
    PatchDeviceBuffer  wt[12], bias[12], bn[12];
    PatchDeviceBuffer  pw, pb, spec, norm, rope;
    H                 *co{nullptr}, *si{nullptr};
    Projections        lt;
    cublasHandle_t     h{};

    struct Group
    {
        cudaGraphExec_t graph = nullptr;

        Group()                         = default;
        Group(const Group &)            = delete;
        Group &operator=(const Group &) = delete;

        ~Group()
        {
            if (graph)
                cudaGraphExecDestroy(graph);
        }
    };

    PatchDeviceBuffer                                 arena;
    int                                               capacity = 0;
    std::map<std::tuple<int, int, int, int>, Group>   full;
    PatchDeviceBuffer                                 header, stableSeg;

    HalfEncoder(int dim, cudaStream_t stream)
        : c(dim)
        , s(stream)
        , lt(stream)
    {
    }

    ~HalfEncoder()
    {
        full.clear();
        if (h)
            cublasDestroy(h);
    }

    void load(const HalfEncoderWeights &model)
    {
        if (c != 384 && c != 768)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported DINO width");
        const size_t wb = 12 * size_t(c) * c * 2, fb = 15 * size_t(c) * 4;
        if (model.layers.size() != 12 * (wb + fb) || model.rope.empty() || model.rope.size() % (2 * 128) != 0
            || model.patch.size() != size_t(c) * (768 * 2 + 1 * 2 + 5 * 2 + 2 * 4))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid FP16 HalfEncoder weights");

        auto upload = [&](PatchDeviceBuffer &dst, const void *src, size_t bytes)
        {
            checkGpu(cudaMemcpy(dst.need(bytes), src, bytes, cudaMemcpyHostToDevice));
        };

        const char    *p = model.layers.data();
        std::vector<H> bb(4 * size_t(c));
        for (int i = 0; i < 12; ++i)
        {
            upload(wt[i], p, wb);
            p += wb;
            upload(bn[i], p, fb);
            for (int j = 0; j < 4 * c; ++j)
            {
                float v = 0.0f;
                std::memcpy(&v, p + 4 * (11 * size_t(c) + size_t(j)), 4);
                bb[size_t(j)] = __float2half(v);
            }
            upload(bias[i], bb.data(), bb.size() * 2);
            p += fb;
        }
        upload(rope, model.rope.data(), model.rope.size());
        co = static_cast<H *>(rope.data());
        si = co + model.rope.size() / 4;

        p           = model.patch.data();
        auto uploadP = [&](PatchDeviceBuffer &dst, size_t n)
        {
            upload(dst, p, n);
            p += n;
        };
        uploadP(pw, 768 * size_t(c) * 2);
        uploadP(pb, size_t(c) * 2);
        uploadP(spec, 5 * size_t(c) * 2);
        uploadP(norm, 2 * size_t(c) * 4);

        checkBlas(cublasCreate(&h), "cublasCreate");
        checkBlas(cublasSetStream(h, s), "cublasSetStream");
    }

    void run(int used, int nt, int np, int n32, int n64, const int2 *seg, const H *pix, H *emb, float *cls,
             float *patch, float *d_peaks_48, bool fixed_rope)
    {
        const bool grouped = !d_peaks_48 && used >= 1024;
        const int  rows    = grouped ? (used + 127) / 128 * 128 : used;
        const int  g32 = (n32 + 15) / 16 * 16, g64 = (n64 + 15) / 16 * 16, g80 = (nt - n32 - n64 + 7) / 8 * 8;
        Group     *group = nullptr;
        if (rows > capacity)
        {
            full.clear();
            arena.reset();
            capacity = 0;
            int next = (rows + 127) / 128 * 128;
            arena.need(size_t(next) * c * 2 * 10);
            capacity = next;
            checkGpu(cudaMemsetAsync(arena.data(), 0, size_t(capacity) * c * 2, s));
        }
        if (grouped)
        {
            auto key = std::make_tuple(rows, g32, g64, g80);
            if (full.count(key) || full.size() < 24)
                group = &full[key];
            int hdr[] = {nt, n32, n64};
            checkGpu(cudaMemcpyAsync(header.as<int>(3), hdr, sizeof(hdr), cudaMemcpyHostToDevice, s));
            // Each segment owns at least one row. Tie the captured address to
            // row capacity, whose growth invalidates all graphs before reuse.
            checkGpu(cudaMemcpyAsync(stableSeg.as<int2>(capacity), seg, size_t(nt) * sizeof(int2),
                                     cudaMemcpyDeviceToDevice, s));
        }

        size_t span = size_t(capacity) * c;
        H     *X = static_cast<H *>(arena.data()), *Y = X + span, *Z = Y + span, *T = Z + span, *U = T + 3 * span;
        float  one = 1.0f, zero = 0.0f;
        checkBlas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, c, np, 768, &one, pw.data(), CUDA_R_16F, 768, pix,
                               CUDA_R_16F, 768, &zero, emb, CUDA_R_16F, c, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        patchBias<<<(np * c + 255) / 256, 256, 0, s>>>(emb, static_cast<const H *>(pb.data()), np * c, c);
        tokensJoin(emb, spec.data(), seg, nt, c, X, s);

        auto blocks = [&]()
        {
            auto gem = [&](const H *x, const H *w, H *y, int n, int k) { lt.gem(x, w, y, rows, n, k); };
            normH<<<(rows + 3) / 4, 128, 0, s>>>(rows, c, X, static_cast<const float *>(bn[0].data()), Y);
            for (int i = 0; i < 12; ++i)
            {
                const auto *a = static_cast<const H *>(wt[i].data());
                const auto *f = static_cast<const float *>(bn[i].data());
                if (d_peaks_48)
                    launchAbsMax(Y, size_t(used) * c, d_peaks_48 + i * 4 + 0, s);
                gem(Y, a, T, 3 * c, c);
                if (grouped)
                {
                    if (g32)
                        segmentAttention<32><<<dim3(c / 64, g32), 64, 0, s>>>(
                            c, static_cast<const int2 *>(stableSeg.data()), T, f + 2 * c, co, si, Y, fixed_rope,
                            static_cast<const int *>(header.data()));
                    if (g64)
                        segmentAttention<64><<<dim3(c / 64, g64), 128, 0, s>>>(
                            c, static_cast<const int2 *>(stableSeg.data()), T, f + 2 * c, co, si, Y, fixed_rope,
                            static_cast<const int *>(header.data()));
                    if (g80)
                        segmentAttention<80><<<dim3(c / 64, g80), 160, 0, s>>>(
                            c, static_cast<const int2 *>(stableSeg.data()), T, f + 2 * c, co, si, Y, fixed_rope,
                            static_cast<const int *>(header.data()));
                }
                else
                {
                    if (n32)
                        segmentAttention<32><<<dim3(c / 64, n32), 64, 0, s>>>(c, seg, T, f + 2 * c, co, si, Y,
                                                                              fixed_rope);
                    if (n64)
                        segmentAttention<64><<<dim3(c / 64, n64), 128, 0, s>>>(c, seg + n32, T, f + 2 * c, co, si, Y,
                                                                               fixed_rope);
                    if (nt > n32 + n64)
                        segmentAttention<80><<<dim3(c / 64, nt - n32 - n64), 160, 0, s>>>(
                            c, seg + n32 + n64, T, f + 2 * c, co, si, Y, fixed_rope);
                }
                if (d_peaks_48)
                    launchAbsMax(Y, size_t(used) * c, d_peaks_48 + i * 4 + 1, s);
                gem(Y, a + 3 * c * c, Z, c, c);
                resNormLaunch(rows, c, Z, X, f + 5 * c, f + 6 * c, f + 7 * c, Y, s);
                if (d_peaks_48)
                    launchAbsMax(Y, size_t(used) * c, d_peaks_48 + i * 4 + 2, s);
                lt.gem(Y, a + 4 * c * c, U, rows, 4 * c, c, static_cast<const H *>(bias[i].data()));
                if (d_peaks_48)
                    launchAbsMax(U, size_t(used) * 4 * c, d_peaks_48 + i * 4 + 3, s);
                gem(U, a + 8 * c * c, Z, c, 4 * c);
                if (i != 11)
                    resNormLaunch(rows, c, Z, X, f + 9 * c, f + 10 * c,
                                  static_cast<const float *>(bn[i + 1].data()), Y, s);
                else
                    addH<<<(rows * c + 255) / 256, 256, 0, s>>>(rows * c, c, Z, X, f + 9 * c, f + 10 * c, X);
            }
        };

        if (!group)
            blocks();
        else
        {
            if (!group->graph)
            {
                struct GraphOwner
                {
                    cudaGraph_t value{};

                    ~GraphOwner()
                    {
                        if (value)
                            cudaGraphDestroy(value);
                    }
                } g;
                checkGpu(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                try
                {
                    blocks();
                }
                catch (...)
                {
                    cudaStreamEndCapture(s, &g.value);
                    throw;
                }
                checkGpu(cudaStreamEndCapture(s, &g.value));
                checkGpu(cudaGraphInstantiate(&group->graph, g.value, nullptr, nullptr, 0));
            }
            checkGpu(cudaGraphLaunch(group->graph, s));
        }

        if (cls && patch)
            tokensSplit(X, seg, nt, c, static_cast<const float *>(norm.data()), 1e-5f, cls, patch, s);
    }
};

HalfEncoder *createHalfEncoder(int dim, cudaStream_t stream, const HalfEncoderWeights &weights)
{
    auto encoder = std::make_unique<HalfEncoder>(dim, stream);
    encoder->load(weights);
    return encoder.release();
}

void destroyHalfEncoder(HalfEncoder *encoder) noexcept
{
    delete encoder;
}

void encodeHalf(HalfEncoder *encoder, int rows, int tiles, int patches, int n32, int n64, const int2 *segments,
                const void *pixels, void *embedding, float *cls, float *patch)
{
    encoder->run(rows, tiles, patches, n32, n64, segments, static_cast<const H *>(pixels), static_cast<H *>(embedding),
                 cls, patch, nullptr, false);
}

void measureHalfPeaks(HalfEncoder *encoder, int rows, int tiles, int patches, int n32, int n64, const int2 *segments,
                      const void *pixels, void *embedding, float *d_peaks_48, bool fixed_rope)
{
    encoder->run(rows, tiles, patches, n32, n64, segments, static_cast<const H *>(pixels), static_cast<H *>(embedding),
                 nullptr, nullptr, d_peaks_48, fixed_rope);
}

} // namespace irt::features::patch
