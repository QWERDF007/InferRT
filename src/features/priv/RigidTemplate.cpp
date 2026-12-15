#include "RigidTemplate.hpp"

#include <inferrt/core/Exception.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <utility>

namespace irt::features::priv {

RigidTemplate::RigidTemplate(const cv::Mat &sample, double max_scale) : size(sample.size())
{
    scale = std::min({1., max_scale, 96. / std::max(size.height, size.width)});
    if (std::min(size.height, size.width) * scale < 8)
        return;
    cv::Mat small;
    cv::resize(sample, small, {}, scale, scale, cv::INTER_AREA);
    try
    {
        matcher.emplace(vision::ShapeModel::create(small));
    }
    catch (const Exception &e)
    {
        if (e.code() != Status::ERROR_INVALID_ARGUMENT)
            throw;
        return; // No usable edges at this resolution. Spatial tokens still supply candidates.
    }
}

std::vector<RigidPose> RigidTemplate::find(const cv::Mat &image, int limit, std::optional<cv::Rect> exclude,
                                           double min_score) const
{
    if (!matcher || std::min(image.rows, image.cols) * scale < 8)
        return {};
    cv::Mat scene;
    cv::resize(image, scene, {}, scale, scale, cv::INTER_AREA);
    // The 96-pixel cap already bounds the working resolution. Refine at
    // this level to keep thin contours distinct before DINO verification.
    vision::ShapeModelFindParams search{.min_score = min_score, .num_matches = limit, .min_level = 1};
    if (exclude)
    {
        const auto &r = *exclude;
        cv::Rect    excluded(cvRound(r.x * scale), cvRound(r.y * scale), std::max(1, cvRound(r.width * scale)),
                             std::max(1, cvRound(r.height * scale)));
        excluded &= cv::Rect({}, scene.size());
        if (!excluded.empty())
            search.exclude = excluded;
    }
    std::vector<RigidPose> result;
    const cv::Point2d      origin((size.width - 1) * .5, (size.height - 1) * .5);
    for (const auto &hit : matcher->find(scene, search))
    {
        const auto   center = (hit.center + cv::Point2d(.5, .5)) / scale - cv::Point2d(.5, .5);
        const double c = std::abs(std::cos(hit.angle_rad)), s = std::abs(std::sin(hit.angle_rad));
        const int    w = cvRound(c * size.width + s * size.height);
        const int    h = cvRound(s * size.width + c * size.height);
        cv::Rect     box(cvRound(center.x - (w - 1) * .5), cvRound(center.y - (h - 1) * .5), w, h);
        if ((box & cv::Rect({}, image.size())) != box || box.empty())
            continue;
        auto matrix = cv::getRotationMatrix2D(origin, -hit.angle_rad * 180 / CV_PI, 1);
        matrix.at<double>(0, 2) += center.x - origin.x;
        matrix.at<double>(1, 2) += center.y - origin.y;
        result.push_back({box, std::move(matrix), hit.angle_rad, float(hit.score)});
    }
    return result;
}

} // namespace irt::features::priv
