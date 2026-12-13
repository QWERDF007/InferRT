#pragma once

#include <inferrt/vision.hpp>
#include <array>

namespace irt::vision {
// One synchronous measurement pass. Never retain a channel across camera frames.
class MeasurementFrame
{
public:
    explicit MeasurementFrame(const cv::Mat &image) : image_(image) {}

    const cv::Mat &channel(ColorChannelMode mode)
    {
        const auto index = static_cast<std::size_t>(mode);
        if (index >= planes_.size())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid color channel mode");
        auto &plane = planes_[index];
        if (plane.empty())
            plane = extractSingleChannel8U(image_, mode);
        return plane;
    }

    LinearMeasurement distance(const DistanceGauge &gauge, const Transform2D &pose);

private:
    const cv::Mat &image_;
    std::array<cv::Mat, 3> planes_;
};
} // namespace irt::vision
