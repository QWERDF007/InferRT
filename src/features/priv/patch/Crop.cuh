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
cudaError_t convertHalf(void *half, float *fp, size_t count, bool toHalf, cudaStream_t stream);
}

namespace irt::features::patch {
void cropDirect(const uint8_t *, int, int, int, int, const Meta *, const uint8_t *, int, int, int, void *, int, bool,
                int, float *, cudaStream_t, const uint8_t *lut = nullptr);
}
