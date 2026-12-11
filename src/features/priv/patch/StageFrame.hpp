#pragma once

#include "Crop.cuh"
#include "PatchBuffers.hpp"

#include <cuda_runtime.h>
#include <opencv2/core/mat.hpp>

#include <cstdint>
#include <vector>

namespace irt::features::patch {

int gatherPairsAvx2(uint8_t *dst, const uint8_t *a, const uint8_t *b, const int *xs, int x, int end, int last);

uint8_t *stageFrame(const cv::Mat &im, std::vector<Meta> &ms, const std::vector<uint8_t> &masks, int dw, int dh,
                    PatchPinnedBuffer &upload, PatchDeviceBuffer &src, cudaStream_t stream);

} // namespace irt::features::patch
