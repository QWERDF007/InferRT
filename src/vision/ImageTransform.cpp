#include <inferrt/vision/ImageTransform.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>

namespace irt::vision {
cv::Mat warpAffineImage(const cv::Mat &image, const Transform2D &transform, bool inverse_mapping,
                        const AffineImageOptions &o)
{
    auto     t    = transform;
    cv::Size size = image.size();
    if (o.adapt_image_size)
    {
        auto                   f = inverse_mapping ? t.inverse().value() : t;
        const double           w = image.cols - 1, h = image.rows - 1;
        std::array<Point2d, 4> corners{
            {{0, 0}, {w, 0}, {w, h}, {0, h}}
        };
        for (auto &p : corners) p = f.apply(p);
        auto lo = corners[0], hi = lo;
        for (auto p : corners)
        {
            lo.x = std::min(lo.x, p.x);
            lo.y = std::min(lo.y, p.y);
            hi.x = std::max(hi.x, p.x);
            hi.y = std::max(hi.y, p.y);
        }
        size = {int(std::ceil(hi.x - lo.x)) + 1, int(std::ceil(hi.y - lo.y)) + 1};
        f.m[2] -= lo.x;
        f.m[5] -= lo.y;
        t               = f;
        inverse_mapping = false;
    }
    const int flags[] = {cv::INTER_NEAREST, cv::INTER_LINEAR, cv::INTER_CUBIC, cv::INTER_LANCZOS4};
    cv::Mat   result;
    cv::warpAffine(image, result, cv::Matx23d(t.m.data()), size,
                   flags[static_cast<int>(o.interpolation)] | (inverse_mapping ? cv::WARP_INVERSE_MAP : 0),
                   o.border_mode, o.border_value);
    return result;
}
} // namespace irt::vision
