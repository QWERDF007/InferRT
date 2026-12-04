#pragma once

#include <inferrt/vision/VisionTypes.hpp>

namespace irt::vision {

struct AffineImageOptions
{
    InterpolationMode interpolation{InterpolationMode::Bilinear};
    bool       adapt_image_size{false}; // False: preserve input canvas size; True: bounding box of warped corners
    int        border_mode{0};          // cv::BORDER_CONSTANT
    cv::Scalar border_value{0.0, 0.0, 0.0, 0.0};
};

// When inverse_mapping == true, `transform` maps output(ref) -> input(cur), computing dst(p) = src(transform(p)).
// Supports CV_8U/CV_16U/CV_16S/CV_32F/CV_64F with 1/3/4 channels; preserves RGB color channels.
INFERRT_VISION_API cv::Mat warpAffineImage(const cv::Mat &image, const Transform2D &transform,
                                           bool inverse_mapping = true, const AffineImageOptions &options = {});

} // namespace irt::vision
