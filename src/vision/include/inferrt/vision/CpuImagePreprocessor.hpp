#pragma once
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/vision/Export.h>
#include <opencv2/core/mat.hpp>

#include <array>

namespace irt::vision {
INFERRT_VISION_API int preprocessInterpolation(Interpolation mode);
INFERRT_VISION_API int preprocessColorConversion(ColorFormat source, ColorFormat destination);

/** Reusable U8 to planar float writer. Use one instance per worker. */
class INFERRT_VISION_API CpuImagePreprocessor
{
public:
    explicit CpuImagePreprocessor(PreprocessSpec spec);
    CpuImagePreprocessor(const CpuImagePreprocessor &)            = delete;
    CpuImagePreprocessor &operator=(const CpuImagePreprocessor &) = delete;

    const PreprocessSpec &spec() const noexcept
    {
        return spec_;
    }

    void write(const cv::Mat &image, float *destination_data, size_t expected_elements);

private:
    PreprocessSpec                        spec_;
    int                                   expected_source_channels_{3};
    int                                   dst_channels_{3};
    int                                   interpolation_{0};
    bool                                  needs_cvt_color_{false};
    int                                   cvt_code_{-1};
    std::array<int, 4>                    channel_map_{0, 1, 2, 3};
    std::array<std::array<float, 256>, 4> lut_{};
    std::array<float, 4>                  pad_fill_{};
    cv::Mat                               cvt_buf_;
    cv::Mat                               resize_buf_;
};
} // namespace irt::vision
