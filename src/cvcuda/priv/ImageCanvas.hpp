#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace irt::cvcuda::priv {
struct CanvasParams
{
    float   mean[4], stddev[4], scale;
    size_t  pitch;
    int     channels, left, top, width, height, content_w, content_h;
    bool    swap_rb, zero_pad;
    uint8_t pad;
};

void writeCanvas(const uint8_t *pixels, float *dst, CanvasParams p, const float *mask, float background_keep,
                 cudaStream_t stream);
void convertImage(const uint8_t *src, size_t pitch, uint8_t *dst, size_t dst_pitch, int width, int height, int sc,
                  int dc, bool blue_first, bool dst_blue_first, cudaStream_t stream);
} // namespace irt::cvcuda::priv
