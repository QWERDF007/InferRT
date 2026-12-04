#pragma once

#include <inferrt/vision/Export.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace irt::vision {

enum class ColorChannelMode : std::uint8_t
{
    LuminanceGray = 0, // BGR/BGRA -> cv::cvtColor GRAY; single-channel passthrough
    Channel0      = 1, // First channel in cv::Mat layout (B for BGR, gray for 1ch)
    ChannelRed    = 2  // Red channel (channel 2 for BGR/BGRA, channel 0 for 1ch); matches HALCON access_channel(1)
};

enum class InterpolationMode : std::uint8_t
{
    Nearest  = 0,
    Bilinear = 1,
    Bicubic  = 2,
    Lanczos4 = 3
};

using Point2d = cv::Point2d;

struct INFERRT_VISION_API Segment2d
{
    Point2d start;
    Point2d end;
    double  length() const noexcept;
    Point2d midpoint() const noexcept;
    Point2d unitDirection() const noexcept; // (end - start) / length
    Point2d unitNormal() const noexcept;    // (-dy, dx) / length (CW +90 deg in x-right/y-down)
};

struct Circle2d
{
    Point2d center;
    double  radius{0.0};
    double  start_angle_rad{0.0};
    double  end_angle_rad{0.0};
    bool    closed{true};
};

struct RotatedRect2d
{
    Point2d center;
    double  width{0.0};
    double  height{0.0};
    double  angle_rad{0.0}; // Positive CW in image (x right, y down) coordinates
};

// 2D affine matrix [m00, m01, tx, m10, m11, ty], mapping reference -> current.
struct INFERRT_VISION_API Transform2D
{
    std::array<double, 6> m{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};

    static Transform2D identity() noexcept;
    static Transform2D fromRigid(double angle_rad, double tx, double ty) noexcept;
    static Transform2D fromSimilarity(double scale, double angle_rad, double tx, double ty) noexcept;

    Point2d                    apply(Point2d p) const noexcept;
    std::optional<Transform2D> inverse() const noexcept;
    Transform2D                compose(const Transform2D &rhs) const noexcept; // (*this) * rhs
    double                     determinant() const noexcept;
    double                     rotationRad() const noexcept; // atan2(m[3], m[0])
    double                     scale() const noexcept;       // sqrt(|det|)
    bool                       isFinite() const noexcept;
    bool                       isRigid(double tol = 1e-6) const noexcept;
    bool                       isSimilarity(double tol = 1e-6) const noexcept;
};

// Single entry-point validation & conversion to CV_8UC1. Throws irt::Exception(ERROR_INVALID_ARGUMENT) on invalid input.
INFERRT_VISION_API cv::Mat extractSingleChannel8U(const cv::Mat   &image,
                                                  ColorChannelMode mode = ColorChannelMode::LuminanceGray);

} // namespace irt::vision
