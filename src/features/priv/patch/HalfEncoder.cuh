#pragma once

#include <cuda_runtime_api.h>

#include <vector>

namespace irt::features::patch {

struct HalfEncoderWeights
{
    std::vector<char> layers;
    std::vector<char> patch;
    std::vector<char> rope;
};

struct HalfEncoder;

HalfEncoder *createHalfEncoder(int dim, cudaStream_t stream, const HalfEncoderWeights &weights);
void         destroyHalfEncoder(HalfEncoder *encoder) noexcept;

void encodeHalf(HalfEncoder *encoder, int rows, int tiles, int patches, int n32, int n64, const int2 *segments,
                const void *pixels, void *embedding, float *cls, float *patch);

void measureHalfPeaks(HalfEncoder *encoder, int rows, int tiles, int patches, int n32, int n64, const int2 *segments,
                      const void *pixels, void *embedding, float *d_peaks_48, bool fixed_rope);

} // namespace irt::features::patch
