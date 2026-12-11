#pragma once

#include "Vectors.cuh"

#include <cuda_runtime.h>
#include <opencv2/core/types.hpp>

#include <cstdint>
#include <vector>

namespace irt::features {
struct RoiFeatureItem;
}

namespace irt::features::patch {

struct Meta
{
    float  m[6]{};
    int    srcX = 0, srcY = 0, srcPitch = 0;
    size_t srcOffset = 0;
    float  padX = 0, padY = 0;
    int    offset = -1, maskW = 0, maskH = 0, left = 0, top = 0;
};

struct TileLayout
{
    int parts = 1, width = 48;
};

// Tile coordinates are local to the ROI, before padding; tall crops are transposed for inference only.
struct CropTile
{
    int roi = 0, part = 0, count = 1;
};

bool       buildGeometry(const RoiFeatureItem &roi, cv::Size img, cv::Size dst, Meta &m,
                         std::vector<uint8_t> &masks);
void       applyLetterbox(Meta &m, int side);
TileLayout computeTileLayout(const Meta &m);

void shapeCoverage(const Meta *meta, const uint8_t *mask, int count, int iw, int ih, int dw, int dh, uint8_t *area,
                   cudaStream_t stream);
void shapeCoverageHost(const Meta *meta, const uint8_t *mask, int count, int iw, int ih, int dw, int dh,
                       uint8_t *area);

void cropHost(const uint8_t *src, int w, int h, size_t step, int channels, const Meta *metas, const uint8_t *mask,
              int n, int dw, int dh, void *out, int kind, bool packed, int grid, float *weights, bool letterbox);
void cropDirect(const uint8_t *src, int w, int h, int step, int ch, const Meta *metas, const uint8_t *mask, int n,
                int dw, int dh, void *out, int kind, bool packed, int grid, float *weights, bool letterbox,
                cudaStream_t stream);

void localInputHost(const uint8_t *src, int iw, int ih, size_t pitch, int ch, const Meta *ms, const uint8_t *poly,
                    const CropTile *tiles, int b, int width, void *input, bool fp8, float *mask);
void localInput(const uint8_t *src, int iw, int ih, int pitch, int ch, const Meta *ms, const uint8_t *poly,
                const CropTile *tiles, int b, int width, void *input, bool fp8, float *mask, cudaStream_t s);

void localPool(const float *cls, const float *patch, const float *mask, const Meta *ms, const CropTile *tiles, int b,
               int width, int d, float *acc, cudaStream_t s);
void localFinish(const float *acc, int n, int d, Vectors out, cudaStream_t s);

void tokensJoin(const void *patches, const void *special, const int2 *segments, int tiles, int d, void *hidden,
                cudaStream_t stream);
void tokensSplit(const void *hidden, const int2 *segments, int tiles, int d, const float *norm, float eps, float *cls,
                 float *patch, cudaStream_t stream);

} // namespace irt::features::patch
