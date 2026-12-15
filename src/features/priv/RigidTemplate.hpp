#pragma once

#include <inferrt/vision/ShapeModel.hpp>
#include <optional>
#include <vector>

namespace irt::features::priv {

struct RigidPose
{
    cv::Rect bbox;
    cv::Mat  alignment; // Template pixel centers to scene pixel centers.
    double   angle;
    float    score;
};

class RigidTemplate
{
public:
    explicit RigidTemplate(const cv::Mat &sample, double max_scale = 1.);
    std::vector<RigidPose> find(const cv::Mat &image, int limit, std::optional<cv::Rect> exclude, double min_score) const;
    cv::Size sampleSize() const { return size; }
    double workingScale() const { return scale; }

private:
    cv::Size size;
    double scale;
    std::optional<vision::ShapeModel> matcher;
};

} // namespace irt::features::priv
