#pragma once

#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/model/Export.h>

namespace irt::model {
enum class SAMImageResizeMode
{
    ResizeLongestSide, ///< SAM v1/EdgeSAM 模式：最长边缩放、补齐正方形。
    StretchSquare,     ///< SAM2ImagePredictor 模式：输入直接拉伸为正方形。
};

/** Image normalization and geometry for SAM v1/EdgeSAM or SAM2. */
INFERRT_MODEL_API PreprocessSpec samImagePreprocessSpec(int width, int height, SAMImageResizeMode mode);
} // namespace irt::model
