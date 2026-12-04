#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace irt::features::patch {
// Unit vectors fit E4M3 with a fixed 2^-8 scale. Rows are padded for Tensor Cores.
struct Vectors
{
    void    *cls = nullptr, *patch = nullptr;
    uint8_t *valid  = nullptr;
    int      stride = 0, cells = 0;
    bool     fp8 = false;

    Vectors at(int i) const
    {
        auto   v   = *this;
        size_t off = size_t(i) * stride * (fp8 ? 1 : 2);
        v.cls      = (char *)cls + off;
        if (patch)
            v.patch = (char *)patch + off * cells;
        if (valid)
            v.valid = valid + size_t(i) * cells;
        return v;
    }
};

struct Hit
{
    int   id;
    float score;
};

void poolNative(const float *cls, const float *patch, const float *weights, int n, int grid, int d, int g, Vectors out,
                cudaStream_t s);
void mergeCandidates(const float *scores, int ld, const int *ids, int n, int rows, int offset, int k, float *best,
                     int *idx, bool first, cudaStream_t s);
void rankPatches(Vectors q, Vectors bank, int n, int dim, int g, int k, const int *ids, const float *coarse, int first,
                 float detail, Hit *pairs, cudaStream_t s);
void coarseScores(Vectors q, Vectors bank, int n, int rows, int dim, float *scores, cudaStream_t stream);
} // namespace irt::features::patch
