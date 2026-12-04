#pragma once
#include <inferrt/vision/ShapeModel.hpp>

namespace irt::vision::matching {
using Accumulate = void (*)(float *, const float *, const float *, int, float, float, bool);
INFERRT_VISION_API void gradientScalar(float *, const float *, const float *, int, float, float, bool);
INFERRT_VISION_API void gradientAvx2(float *, const float *, const float *, int, float, float, bool);
INFERRT_VISION_API void gradientAvx512(float *, const float *, const float *, int, float, float, bool);
Accumulate              gradientKernel();
using NormalizeNcc = void (*)(float *, const float *, const float *, const float *, int, double, double, bool);
INFERRT_VISION_API void nccScalar(float *, const float *, const float *, const float *, int, double, double, bool);
INFERRT_VISION_API void nccAvx2(float *, const float *, const float *, const float *, int, double, double, bool);
INFERRT_VISION_API void nccAvx512(float *, const float *, const float *, const float *, int, double, double, bool);
NormalizeNcc            nccKernel();
} // namespace irt::vision::matching
