#pragma once
#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/ShapeModel.hpp>
#include <opencv2/imgproc.hpp>

#include <functional>

namespace irt::vision::matching {
inline void require(bool condition, const char *message)
{
    if (!condition)
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, message);
}

struct Domain
{
    cv::Mat       pixels, mask;
    cv::Point     offset, anchor;
    Point2d       origin;
    RotatedRect2d box;
    double        radius{};
    Domain() = default;
    Domain(const cv::Mat &, const cv::Mat &, cv::Point initial = {});
};

struct Level
{
    cv::Mat   pixels, mask;
    cv::Point anchor;
};

std::vector<Level>   levels(const Domain &, int count);
std::vector<cv::Mat> pyramid(cv::Mat image, int count);

struct Pose
{
    Point2d center;
    double  angle{}, scale{1}, score{};
};

struct Range
{
    double lo, hi, step;
};

struct Search
{
    Range         angle, scale;
    int           top, bottom, count;
    double        threshold, overlap;
    OverlapMetric metric;
    int           timeout, parallelism;
    bool          tolerant;
    std::optional<cv::Rect> exclude{};
};

using Response = std::function<cv::Mat(int, double, double, cv::Rect)>;
void   quadraticPeak(Pose &, Range angles, Range scales, const std::function<cv::Mat(double, double, cv::Rect)> &);
Domain readDomain(const cv::FileStorage &);
using Refine = std::function<void(Pose &, int)>;
std::vector<Pose> search(const Domain &, const Search &, cv::Size, const cv::Mat &, const Response &, const Refine &);
Transform2D       transform(Point2d reference, Point2d current, double angle, double scale = 1);
int               levelCount(cv::Size, int requested);
double            angleStep(double radius, double requested);
float             sample(const cv::Mat &image, Point2d point);
cv::FileStorage   writer(const char *kind, const Domain &d);
cv::FileStorage   reader(std::span<const std::uint8_t>, const char *kind);
} // namespace irt::vision::matching
