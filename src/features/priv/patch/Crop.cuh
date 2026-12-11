#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace irt::features::patch {
struct Meta
{
    float m[6], x0, y0, x1, y1, roiW, roiH;
    int   offset = -1, maskW = 0, maskH = 0, left = 0, top = 0;
};
} // namespace irt::features::patch

namespace irt::features::patch {
void cropHost(const uint8_t *src, int w, int h, size_t step, int channels, const Meta *metas, const uint8_t *mask,
              int n, int dw, int dh, void *out, int kind, bool packed, int grid, float *weights);
void cropDirect(const uint8_t *, int, int, int, int, const Meta *, const uint8_t *, int, int, int, void *, int, bool,
                int, float *, cudaStream_t, const uint8_t *lut = nullptr);
}
