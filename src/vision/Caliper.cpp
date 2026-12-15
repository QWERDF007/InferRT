#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/Caliper.hpp>
#include "priv/CaliperScan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

namespace irt::vision {
namespace {
constexpr double invalid = std::numeric_limits<double>::quiet_NaN();

struct ProfileGrid
{
    Point2d              axis, tangent;
    double               step, half;
    std::vector<Point2d> starts;
    std::vector<double>  across;

    ProfileGrid(Point2d center, Point2d direction, double length, Point2d average, double width, double spacing,
                std::size_t budget)
        : axis(direction)
        , tangent(average)
        , step(spacing)
        , half(length)
    {
        if (!(length > 0 && width >= 0 && spacing >= 0.25 && spacing <= 1) || !std::isfinite(center.x)
            || !std::isfinite(center.y))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid caliper geometry");
        const double samples = std::floor(length / spacing) * 2 + 1, slices = std::max(1., std::round(width * 2) + 1);
        if (samples > std::numeric_limits<int>::max() || slices > std::numeric_limits<int>::max()
            || !(samples * slices <= budget))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Caliper exceeds sample budget");
        half = 0.5 * (samples - 1) * step;
        starts.reserve(static_cast<std::size_t>(samples));
        across.reserve(static_cast<std::size_t>(slices));
        for (int i = 0; i < int(samples); ++i) starts.push_back(center + axis * (i * step - half));
        for (int i = 0; i < int(slices); ++i)
            across.push_back(slices == 1 ? 0. : -width + (2 * width * i) / (slices - 1));
    }
};

double kernelWeight(double x, InterpolationMode mode)
{
    x = std::abs(x);
    if (mode == InterpolationMode::Bicubic)
    {
        constexpr double a = -0.75;
        if (x < 1)
            return ((a + 2) * x - (a + 3)) * x * x + 1;
        return x < 2 ? ((a * x - 5 * a) * x + 8 * a) * x - 4 * a : 0;
    }
    if (x == 0)
        return 1;
    const double t = std::numbers::pi * x;
    return x < 4 ? 4 * std::sin(t) * std::sin(t / 4) / (t * t) : 0;
}

double pixel(const cv::Mat &im, Point2d p, InterpolationMode mode)
{
    if (!(p.x >= 0 && p.x <= im.cols - 1 && p.y >= 0 && p.y <= im.rows - 1))
        return invalid;
    if (mode == InterpolationMode::Nearest)
        return im.at<unsigned char>(cvRound(p.y), cvRound(p.x));
    const int    x = int(p.x), y = int(p.y);
    const double fx = p.x - x, fy = p.y - y;
    if (mode == InterpolationMode::Bilinear)
    {
        const auto *a = im.ptr<unsigned char>(y), *b = im.ptr<unsigned char>(std::min(y + 1, im.rows - 1));
        const int   x1 = std::min(x + 1, im.cols - 1);
        return (1 - fy) * (a[x] + fx * (a[x1] - a[x])) + fy * (b[x] + fx * (b[x1] - b[x]));
    }
    const int r = mode == InterpolationMode::Bicubic ? 2 : 4;
    if (x - r + 1 < 0 || y - r + 1 < 0 || x + r >= im.cols || y + r >= im.rows)
        return invalid;
    double sum = 0, weights = 0;
    for (int j = 1 - r; j <= r; ++j)
    {
        const auto  *row = im.ptr<unsigned char>(y + j);
        const double wy  = kernelWeight(fy - j, mode);
        for (int i = 1 - r; i <= r; ++i)
        {
            const double w = wy * kernelWeight(fx - i, mode);
            sum += row[x + i] * w;
            weights += w;
        }
    }
    return sum / weights;
}

IntensityProfile1D sample(const cv::Mat &im, const ProfileGrid &grid, InterpolationMode mode)
{
    if (im.type() != CV_8UC1 || im.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected gray 8-bit image");
    IntensityProfile1D profile{grid.step, grid.half, {}};
    profile.values.reserve(grid.starts.size());
    for (auto p : grid.starts)
    {
        double sum = 0;
        for (double offset : grid.across) sum += pixel(im, p + offset * grid.tangent, mode);
        profile.values.push_back(sum / grid.across.size());
    }
    return profile;
}

int radius(double sigma, double step)
{
    if (!(sigma >= 0.4 && sigma <= 100 && step >= 0.25 && step <= 1))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid Gaussian scale or sample step");
    return std::max(2, int(std::ceil(4 * sigma / step)));
}

double splinePeak(const std::vector<double> &g, int i, double sign)
{
    // Natural cubic spline on five samples. Solve its three interior curvatures.
    const double a = 6 * sign * (g[i - 2] - 2 * g[i - 1] + g[i]), b = 6 * sign * (g[i - 1] - 2 * g[i] + g[i + 1]),
                 c   = 6 * sign * (g[i] - 2 * g[i + 1] + g[i + 2]);
    const double mid = (4 * b - a - c) / 14, left = (a - mid) / 4, right = (c - mid) / 4;
    for (int side = 0; side < 2; ++side)
    {
        const int    j = i - 1 + side;
        const double u = side ? mid : left, v = side ? right : mid;
        const double d     = sign * (g[j + 1] - g[j]) - (2 * u + v) / 6;
        auto         slope = [&](double t)
        {
            return d + u * t + 0.5 * (v - u) * t * t;
        };
        if (slope(0) >= 0 && slope(1) <= 0)
        {
            double lo = 0, hi = 1;
            for (int k = 0; k < 32; ++k)
            {
                double t = (lo + hi) / 2;
                if (slope(t) > 0)
                    lo = t;
                else
                    hi = t;
            }
            return j - i + (lo + hi) / 2;
        }
    }
    return invalid;
}

std::vector<Edge1D> detect(const IntensityProfile1D &p, const MeasureRectangle2 &rect, const auto &filter,
                           std::size_t *subpixel_failures = nullptr)
{
    const auto threshold = filter.options.threshold;
    const auto mode = filter.options.subpixel_mode;
    if (!(threshold >= 0))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Negative edge threshold");
    const auto          g = convolveProfileValid(p, filter.first);
    std::vector<double> d2;
    if (mode == SubpixelPeakMode::GaussianZeroCrossing)
        d2 = convolveProfileValid(p, filter.second);
    const Point2d       axis{std::cos(rect.angle_rad), std::sin(rect.angle_rad)};
    std::vector<Edge1D> out;
    for (int i = 1; i + 1 < int(g.size()); ++i)
    {
        double h = g[i], s = h >= 0 ? 1. : -1.;
        if (!(std::abs(h) >= threshold && s * h > s * g[i - 1] && s * h >= s * g[i + 1]))
            continue;
        double delta = invalid;
        if (mode == SubpixelPeakMode::GaussianZeroCrossing)
        {
            for (int j = i - 1; j <= i; ++j)
                if (s * d2[j] >= 0 && s * d2[j + 1] <= 0 && d2[j] != d2[j + 1])
                {
                    delta = j - i + d2[j] / (d2[j] - d2[j + 1]);
                    break;
                }
        }
        else if (mode == SubpixelPeakMode::CubicSpline)
        {
            if (i >= 2 && i + 2 < int(g.size()))
                delta = splinePeak(g, i, s);
        }
        else
            delta = 0.5 * (g[i - 1] - g[i + 1]) / (g[i - 1] - 2 * h + g[i + 1]);
        if (!std::isfinite(delta))
        {
            if (subpixel_failures)
                ++(*subpixel_failures);
            continue;
        }
        const double offset = (i + delta) * p.step - p.half_length;
        out.push_back({rect.center + offset * axis, offset, h, 0});
    }
    return out;
}
} // namespace

std::vector<double> analyticGaussianDerivativeKernel(double sigma, double step, bool normalized)
{
    const int           r = radius(sigma, step);
    std::vector<double> k(2 * r + 1);
    double              norm = 0;
    for (int i = 1; i <= r; ++i)
    {
        const double x = i * step, w = x * std::exp(-0.5 * x * x / (sigma * sigma));
        k[r + i] = w;
        k[r - i] = -w;
        norm += normalized ? w : 2 * w * x;
    }
    for (auto &v : k) v /= norm;
    return k;
}

std::vector<double> analyticGaussianSecondDerivativeKernel(double sigma, double step)
{
    const int           r = radius(sigma, step);
    std::vector<double> k(2 * r + 1);
    const double        ss = sigma * sigma;
    for (int i = 1; i <= r; ++i)
    {
        double x = i * step;
        k[r + i] = k[r - i] = (x * x - ss) * std::exp(-0.5 * x * x / ss) / (ss * ss);
        k[r] -= 2 * k[r + i];
    }
    return k;
}

std::vector<double> convolveProfileValid(const IntensityProfile1D &p, const std::vector<double> &k)
{
    if (k.empty() || k.size() % 2 == 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected odd kernel");
    std::vector<double> out(p.values.size(), invalid);
    const auto          r = k.size() / 2;
    for (std::size_t i = r; i + r < p.values.size(); ++i)
        out[i] = std::inner_product(k.begin(), k.end(), p.values.begin() + i - r, 0.0);
    return out;
}

IntensityProfile1D sampleIntensityProfile(const cv::Mat &im, Point2d center, Point2d axis, double half, Point2d tangent,
                                          double width, double step, InterpolationMode mode, std::size_t budget)
{
    return sample(im, ProfileGrid(center, axis, half, tangent, width, step, budget), mode);
}

struct CaliperHandle::Impl
{
    MeasureRectangle2 rect;
    cv::Size          size;
    ProfileGrid       grid;

    Impl(const MeasureRectangle2 &r, cv::Size sz, double step)
        : rect(r)
        , size(sz)
        , grid(r.center, {std::cos(r.angle_rad), std::sin(r.angle_rad)}, r.length1,
               {-std::sin(r.angle_rad), std::cos(r.angle_rad)}, r.length2, step, 8000000)
    {
    }
};

CaliperHandle::CaliperHandle(const MeasureRectangle2 &r, cv::Size size, double step)
    : impl_(std::make_unique<Impl>(r, size, step))
{
}

CaliperHandle::~CaliperHandle()                                    = default;
CaliperHandle::CaliperHandle(CaliperHandle &&) noexcept            = default;
CaliperHandle &CaliperHandle::operator=(CaliperHandle &&) noexcept = default;

const MeasureRectangle2 &CaliperHandle::geometry() const noexcept
{
    return impl_->rect;
}

cv::Size CaliperHandle::imageSize() const noexcept
{
    return impl_->size;
}

IntensityProfile1D CaliperHandle::sampleProfile(const cv::Mat &im) const
{
    if (im.size() != impl_->size)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image size differs from caliper geometry");
    return sample(im, impl_->grid, geometry().interpolation);
}

std::vector<Edge1D> CaliperHandle::measurePos(const cv::Mat &im) const
{
    return measurePos(im, {.sample_step = impl_->grid.step});
}

std::vector<Edge1D> CaliperHandle::measurePos(const cv::Mat &im, const MeasurePosParams &o) const
{
    if (o.sample_step != impl_->grid.step)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Caliper sampling step differs from its grid");
    bool observable;
    return scanEdges(*this, extractSingleChannel8U(im, o.channel_mode), EdgeFilter(o), {}, observable, nullptr);
}

double peakMargin(const MeasurePosParams &o)
{
    const int neighbors = o.subpixel_mode == SubpixelPeakMode::CubicSpline ? 2 : 1;
    return (radius(o.sigma, o.sample_step) + neighbors) * o.sample_step;
}

std::vector<Edge1D> scanEdges(const CaliperHandle &handle, const cv::Mat &gray,
                              const EdgeFilter<MeasurePosParams> &filter, OffsetRange offsets,
                              bool &observable, std::vector<Point2d> *candidates,
                              std::size_t *subpixel_failures)
{
    const auto &o = filter.options;
    const auto profile = handle.sampleProfile(gray);
    const auto margin = int(peakMargin(o) / profile.step + .5);
    observable = false;
    int run = 0;
    for (int i = 0; i < int(profile.values.size()); ++i)
    {
        run = std::isfinite(profile.values[i]) ? run + 1 : 0;
        const double center = (i - margin) * profile.step - profile.half_length;
        if (run > 2 * margin && (!offsets || (center >= offsets->first && center <= offsets->second)))
        {
            observable = true;
            break;
        }
    }
    auto out = detect(profile, handle.geometry(), filter, subpixel_failures);
    std::erase_if(out,
                  [&](auto e)
                  {
                      return (offsets && (e.offset < offsets->first || e.offset > offsets->second))
                          || (o.transition == EdgeTransition::Positive && e.amplitude < 0)
                          || (o.transition == EdgeTransition::Negative && e.amplitude > 0);
                  });
    if (candidates)
        for (const auto &edge : out)
            candidates->push_back(edge.position);
    if (out.size() > 1 && o.select != EdgeSelect::All)
    {
        auto it = out.begin();
        if (o.select == EdgeSelect::Last)
            it = out.end() - 1;
        if (o.select == EdgeSelect::Nearest)
            it = std::min_element(out.begin(), out.end(),
                                  [](auto a, auto b) { return std::abs(a.offset) < std::abs(b.offset); });
        if (o.select == EdgeSelect::Strongest)
            it = std::max_element(out.begin(), out.end(),
                                  [](auto a, auto b) { return std::abs(a.amplitude) < std::abs(b.amplitude); });
        const auto chosen = *it;
        out.assign(1, chosen);
    }
    for (std::size_t i = 1; i < out.size(); ++i) out[i - 1].distance_to_next = out[i].offset - out[i - 1].offset;
    return out;
}

EdgePairMeasurement CaliperHandle::measurePairResult(const cv::Mat &im) const
{
    return measurePairResult(im, {.sample_step = impl_->grid.step});
}

std::vector<EdgePair1D> CaliperHandle::measurePairs(const cv::Mat &im) const
{
    return measurePairResult(im).pairs;
}

EdgePairMeasurement CaliperHandle::measurePairResult(const cv::Mat &im, const MeasurePairsParams &o) const
{
    if (o.sample_step != impl_->grid.step)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Caliper sampling step differs from its grid");
    if (o.select != EdgeSelect::All && o.select != EdgeSelect::First && o.select != EdgeSelect::Last)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Edge pairs support All, First or Last");
    return scanPairs(*this, extractSingleChannel8U(im, o.channel_mode), EdgeFilter(o));
}

EdgePairMeasurement scanPairs(const CaliperHandle &handle, const cv::Mat &gray,
                              const EdgeFilter<MeasurePairsParams> &filter)
{
    const auto &o = filter.options;
    auto edges = detect(handle.sampleProfile(gray), handle.geometry(), filter);
    const bool          strongest = o.transition == PairTransition::AllStrongest
                                 || o.transition == PairTransition::PositiveStrongest
                                 || o.transition == PairTransition::NegativeStrongest;
    std::vector<Edge1D> chosen;
    for (auto e : edges)
    {
        if (!chosen.empty() && (e.amplitude > 0) == (chosen.back().amplitude > 0))
        {
            if (strongest && std::abs(e.amplitude) > std::abs(chosen.back().amplitude))
                chosen.back() = e;
        }
        else
            chosen.push_back(e);
    }
    EdgePairMeasurement result;
    auto               &pairs = result.pairs;
    const bool positive = o.transition == PairTransition::Positive || o.transition == PairTransition::PositiveStrongest;
    const bool negative = o.transition == PairTransition::Negative || o.transition == PairTransition::NegativeStrongest;
    for (std::size_t i = 0; i + 1 < chosen.size();)
    {
        auto a = chosen[i], b = chosen[i + 1];
        if ((positive && a.amplitude < 0) || (negative && a.amplitude > 0))
        {
            ++i;
            continue;
        }
        a.distance_to_next = b.offset - a.offset;
        pairs.push_back({a, b, a.distance_to_next, 0});
        i += 2;
    }
    result.unpaired_count = int(chosen.size() - pairs.size() * 2);
    if (pairs.size() > 1 && (o.select == EdgeSelect::First || o.select == EdgeSelect::Last))
    {
        auto selected = o.select == EdgeSelect::First ? pairs.front() : pairs.back();
        pairs.assign(1, selected);
    }
    for (std::size_t i = 1; i < pairs.size(); ++i)
        pairs[i - 1].inter_distance = pairs[i].first.offset - pairs[i - 1].second.offset;
    return result;
}

std::vector<EdgePair1D> CaliperHandle::measurePairs(const cv::Mat &im, const MeasurePairsParams &o) const
{
    return measurePairResult(im, o).pairs;
}

std::vector<Edge1D> measurePos(const cv::Mat &im, const MeasureRectangle2 &r, const MeasurePosParams &o)
{
    return CaliperHandle(r, im.size(), o.sample_step).measurePos(im, o);
}

std::vector<EdgePair1D> measurePairs(const cv::Mat &im, const MeasureRectangle2 &r, const MeasurePairsParams &o)
{
    return CaliperHandle(r, im.size(), o.sample_step).measurePairs(im, o);
}
} // namespace irt::vision
