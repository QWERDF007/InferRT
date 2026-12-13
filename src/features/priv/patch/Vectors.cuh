#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace irt::features::patch {

struct Vectors
{
    void    *cls    = nullptr;
    void    *patch  = nullptr;
    uint8_t *valid  = nullptr;
    int      stride = 0;
    int      cells  = 0;
    bool     fp8    = false;
    uint8_t *area   = nullptr;

    Vectors at(int i) const noexcept
    {
        const size_t elem = fp8 ? 1u : 2u;
        auto        *c    = static_cast<char *>(cls);
        auto        *p    = static_cast<char *>(patch);
        return {
            c + size_t(i) * stride * elem,
            cells ? p + size_t(i) * cells * stride * elem : nullptr,
            cells ? valid + size_t(i) * cells : nullptr,
            stride,
            cells,
            fp8,
            area ? area + size_t(i) * cells : nullptr,
        };
    }
};

// A negative id denotes a missing candidate. Sorted results keep these at the end.
struct Hit
{
    int   id;
    float score;
};

void halfToFloat(const void *src, float *dst, size_t count, cudaStream_t stream);

void poolNative(const float *cls, const float *patch, const float *weights, int n, int grid, int d, int g, Vectors out,
                cudaStream_t stream);

void fp8InverseNorm(Vectors q, int n, float *out, cudaStream_t stream);

void smallCandidates(Vectors q, Vectors lib, int n, int d, int first, int count, int k, int *ids, const float *inverse,
                     cudaStream_t stream);

void mergeCandidates(const float *scores, int ld, const float *bankNorm, const float *queryNorm, int n, int rows,
                     int offset, int k, float *best, int *idx, bool first, cudaStream_t stream);

void rankPatches(Vectors q, Vectors bank, int n, int dim, int g, int k, const int *ids, const float *coarse, int first,
                 float detail, float shapeWeight, Hit *pairs, cudaStream_t stream);

void selectRanked(const Hit *pairs, int n, int k, int take, Hit *results, cudaStream_t stream);

} // namespace irt::features::patch
