#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/VisionTypes.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace irt::vision {
double Segment2d::length() const noexcept
{
    return cv::norm(end - start);
}

Point2d Segment2d::midpoint() const noexcept
{
    return (start + end) * 0.5;
}

Point2d Segment2d::unitDirection() const noexcept
{
    return (end - start) / length();
}

Point2d Segment2d::unitNormal() const noexcept
{
    const auto d = unitDirection();
    return {-d.y, d.x};
}

Transform2D Transform2D::identity() noexcept
{
    return {};
}

Transform2D Transform2D::fromRigid(double a, double x, double y) noexcept
{
    return fromSimilarity(1, a, x, y);
}

Transform2D Transform2D::fromSimilarity(double s, double a, double x, double y) noexcept
{
    const double c = s * std::cos(a), t = s * std::sin(a);
    return {
        {c, -t, x, t, c, y}
    };
}

Point2d Transform2D::apply(Point2d p) const noexcept
{
    return {m[0] * p.x + m[1] * p.y + m[2], m[3] * p.x + m[4] * p.y + m[5]};
}

double Transform2D::determinant() const noexcept
{
    return m[0] * m[4] - m[1] * m[3];
}

double Transform2D::rotationRad() const noexcept
{
    return std::atan2(m[3], m[0]);
}

double Transform2D::scale() const noexcept
{
    return std::sqrt(std::abs(determinant()));
}

bool Transform2D::isFinite() const noexcept
{
    return std::all_of(m.begin(), m.end(), [](double v) { return std::isfinite(v); });
}

bool Transform2D::isSimilarity(double tol) const noexcept
{
    const double s2 = m[0] * m[0] + m[3] * m[3];
    return isFinite() && determinant() > 0 && std::abs(m[0] * m[1] + m[3] * m[4]) <= tol * s2
        && std::abs(s2 - m[1] * m[1] - m[4] * m[4]) <= tol * s2;
}

bool Transform2D::isRigid(double tol) const noexcept
{
    return isSimilarity(tol) && std::abs(determinant() - 1) <= tol;
}

Transform2D Transform2D::compose(const Transform2D &rhs) const noexcept
{
    const auto &b = rhs.m;
    const auto  t = apply({b[2], b[5]});
    return {
        {m[0] * b[0] + m[1] * b[3], m[0] * b[1] + m[1] * b[4], t.x, m[3] * b[0] + m[4] * b[3],
         m[3] * b[1] + m[4] * b[4], t.y}
    };
}

std::optional<Transform2D> Transform2D::inverse() const noexcept
{
    const double det = determinant();
    if (!isFinite() || det == 0 || !std::isfinite(det))
        return std::nullopt;
    return Transform2D{
        {m[4] / det, -m[1] / det, (m[1] * m[5] - m[4] * m[2]) / det, -m[3] / det, m[0] / det,
         (m[3] * m[2] - m[0] * m[5]) / det}
    };
}

cv::Mat extractSingleChannel8U(const cv::Mat &image, ColorChannelMode mode)
{
    if (mode != ColorChannelMode::LuminanceGray && mode != ColorChannelMode::Channel0
        && mode != ColorChannelMode::ChannelRed)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid color channel mode");
    const int n = image.channels();
    if (image.empty() || image.dims != 2 || image.depth() != CV_8U || (n != 1 && n != 3 && n != 4))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected 8-bit gray, BGR or BGRA image");
    if (n == 1)
        return image;
    cv::Mat result;
    if (mode == ColorChannelMode::LuminanceGray)
        cv::cvtColor(image, result, n == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
    else
        cv::extractChannel(image, result, mode == ColorChannelMode::ChannelRed ? 2 : 0);
    return result;
}
} // namespace irt::vision
