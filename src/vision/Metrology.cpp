#include <inferrt/core/Exception.hpp>
#include <inferrt/vision.hpp>
#include "priv/CaliperScan.hpp"
#include "priv/MeasurementFrame.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <variant>

namespace irt::vision {
namespace {
using Geometry = std::variant<Segment2d, Circle2d>;

struct Measurement
{
    Geometry                           reference;
    MetrologyObjectParams              options;
    bool                               clockwise{true};
    std::vector<MeasureRectangle2>     regions;
    std::vector<MetrologyLineResult>   lines;
    std::vector<MetrologyCircleResult> circles;
    std::string failure;
    std::size_t support{}, observable{}, out_of_bounds_count{}, low_contrast_count{}, subpixel_failed_count{};
    OffsetRange offsets;
    std::vector<Point2d> *candidates{};
};

constexpr double tau = 2 * std::numbers::pi;

int countFor(double length, double distance, int requested, int extra, int minimum)
{
    const double n = requested ? requested : std::max(double(minimum), std::ceil(length / distance) + extra);
    if (!(n >= minimum && n <= std::numeric_limits<int>::max()))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid caliper count");
    return int(n);
}

std::vector<MeasureRectangle2> place(const Geometry &source, const MetrologyObjectParams &o, const Transform2D &t,
                                     bool clockwise)
{
    std::vector<MeasureRectangle2> regions;
    auto                           append = [&](Point2d p, double a)
    {
        regions.push_back({t.apply(p), a + t.rotationRad(), o.measure_length1, o.measure_length2, o.interpolation});
    };
    if (auto line = std::get_if<Segment2d>(&source))
    {
        const int count = countFor(line->length(), o.measure_distance, o.num_measures, 1, 2);
        auto      d     = line->end - line->start;
        for (int i = 0; i < count; ++i)
            append(line->start + (double(i) / (count - 1)) * d, std::atan2(d.y, d.x) + tau / 4);
    }
    else
    {
        auto  &c   = std::get<Circle2d>(source);
        double arc = std::fmod((clockwise ? 1 : -1) * (c.end_angle_rad - c.start_angle_rad), tau);
        if (arc < 0)
            arc += tau;
        if (c.closed)
            arc = tau;
        int count = countFor(c.radius * arc, o.measure_distance, o.num_measures, 0, c.closed ? 3 : 4);
        for (int i = 0; i < count; ++i)
        {
            double a = c.start_angle_rad + (clockwise ? 1 : -1) * arc * i / (c.closed ? count : count - 1);
            append(c.center + c.radius * Point2d{std::cos(a), std::sin(a)}, a);
        }
    }
    return regions;
}

struct Detected
{
    Edge1D      edge;
    std::size_t index;
};

using Result = std::variant<MetrologyLineResult, MetrologyCircleResult>;

std::optional<Result> measure(Measurement &m, std::vector<Detected> &edges, int polarity, bool consume)
{
    const auto                   &o = m.options;
    std::vector<Point2d>          pts;
    std::vector<const Detected *> kept;
    for (auto &e : edges)
        if (polarity == 0 || (e.edge.amplitude > 0 ? 1 : -1) == polarity)
        {
            pts.push_back(e.edge.position);
            kept.push_back(&e);
        }
    bool circle = std::holds_alternative<Circle2d>(m.reference);
    m.support = 0;
    m.failure = "insufficient_edges";
    if (pts.size() < (circle ? 3u : 2u))
        return {};
    m.failure = "fit_failed";
    LineFitParams lp;
    lp.algorithm             = LineFitAlgorithm::MsacLoRansac;
    lp.rand_seed             = o.rand_seed;
    lp.distance_threshold    = o.distance_threshold;
    lp.max_ransac_iterations = o.max_num_iterations;
    CircleFitParams cp;
    cp.algorithm             = o.circle_fit;
    cp.rand_seed             = o.rand_seed;
    cp.distance_threshold    = o.distance_threshold;
    cp.max_ransac_iterations = o.max_num_iterations;
    std::optional<LineFitResult>   l;
    std::optional<CircleFitResult> c;
    auto                           fit = [&]()
    {
        if (circle)
        {
            c = fitCircle(pts, cp);
            return bool(c);
        }
        l = fitLine(pts, lp);
        return bool(l);
    };
    if (!fit())
        return {};
    // Each caliper votes at most once for an instance.
    std::vector<const Detected *> chosen(m.regions.size());
    std::vector<double>           best(m.regions.size(), std::numeric_limits<double>::infinity());
    for (auto e : kept)
    {
        auto   p = e->edge.position;
        double r
            = circle ? std::abs(cv::norm(p - c->center) - c->radius) : std::abs(l->nx * p.x + l->ny * p.y - l->dist);
        if (r <= o.distance_threshold && r < best[e->index])
        {
            best[e->index]   = r;
            chosen[e->index] = e;
        }
    }
    std::erase(chosen, nullptr);
    pts.clear();
    for (auto e : chosen) pts.push_back(e->edge.position);
    if (pts.size() < (circle ? 3u : 2u) || !fit())
        return {};
    const auto &in    = circle ? c->inlier_indices : l->inlier_indices;
    double      score = double(in.size()) / m.regions.size();
    m.support = in.size();
    if (score < o.min_score)
    {
        m.failure = "insufficient_support";
        return {};
    }
    Result                        result;
    std::vector<const Detected *> used;
    int                           pos = 0, neg = 0;
    std::vector<Point2d>          points;
    for (auto i : in)
    {
        auto e = chosen[i];
        used.push_back(e);
        points.push_back(e->edge.position);
        (e->edge.amplitude > 0 ? pos : neg)++;
    }
    if (circle)
    {
        MetrologyCircleResult r;
        r.circle = {c->center, c->radius, c->start_phi_rad, c->end_phi_rad, std::get<Circle2d>(m.reference).closed};
        r.angular_coverage_deg = c->angular_coverage_deg;
        r.score                = score;
        r.rms                  = c->rms;
        r.used_edges           = points;
        r.positive_edges       = pos;
        r.negative_edges       = neg;
        for (auto e : used)
        {
            r.edge_angles_deg.push_back(m.regions[e->index].angle_rad * 360 / tau);
            r.edge_offsets.push_back(e->edge.offset);
        }
        result = std::move(r);
    }
    else
    {
        Point2d n{l->nx, l->ny};
        auto    project = [&](Point2d p)
        {
            return p - n * (n.dot(p) - l->dist);
        };
        auto a = project(m.regions.front().center), b = project(m.regions.back().center);
        if (!o.instances_outside_measure_regions
            && (cv::norm(a - m.regions.front().center) > o.measure_length1
                || cv::norm(b - m.regions.back().center) > o.measure_length1))
            return {};
        result = MetrologyLineResult{
            {a, b},
            n.x, n.y, l->dist, score, l->rms, std::move(points), pos, neg
        };
    }
    if (consume)
    {
        std::vector<bool> gone(edges.size());
        for (auto ptr : used) gone[ptr - edges.data()] = true;
        std::vector<Detected> rest;
        for (std::size_t i = 0; i < edges.size(); ++i)
            if (!gone[i])
                rest.push_back(edges[i]);
        edges = std::move(rest);
    }
    return result;
}

void applyObject(Measurement &m, const cv::Mat &gray, Geometry initial, const Transform2D &transform)
{
    auto &o = m.options;
    m.lines.clear();
    m.circles.clear();
    m.regions = place(initial, o, transform, m.clockwise);
    MeasurePosParams      p;
    p.sigma               = o.measure_sigma;
    p.threshold           = o.measure_threshold;
    p.sample_step         = o.sample_step;
    p.select              = o.select;
    p.contrast_normalized = o.contrast_normalized;
    p.subpixel_mode       = o.subpixel_mode;
    p.transition          = o.transition == MetrologyTransition::Positive ? EdgeTransition::Positive
                          : o.transition == MetrologyTransition::Negative ? EdgeTransition::Negative
                                                                          : EdgeTransition::All;
    const EdgeFilter filter(p);
    auto scan = [&]()
    {
        std::vector<Detected> detections;
        m.observable            = 0;
        m.out_of_bounds_count   = 0;
        m.low_contrast_count    = 0;
        m.subpixel_failed_count = 0;
        if (m.candidates)
            m.candidates->clear();
        for (std::size_t i = 0; i < m.regions.size(); ++i)
        {
            bool        visible{};
            std::size_t subpixel_failures{};
            CaliperHandle handle(m.regions[i], gray.size(), p.sample_step);
            const auto found = scanEdges(handle, gray, filter, m.offsets, visible, m.candidates, &subpixel_failures);
            for (const auto &edge : found)
                detections.push_back({edge, i});
            m.observable += visible;
            if (!visible)
                ++m.out_of_bounds_count;
            else if (found.empty())
            {
                if (subpixel_failures > 0)
                    ++m.subpixel_failed_count;
                else
                    ++m.low_contrast_count;
            }
        }
        return detections;
    };
    auto edges = scan();
    auto next  = [&](bool consume) -> std::optional<Result>
    {
        int sign = 0;
        if (o.transition == MetrologyTransition::Uniform)
        {
            auto a = measure(m, edges, 1, false), b = measure(m, edges, -1, false);
            auto score = [](const auto &r)
            {
                return r ? std::visit([](const auto &e) { return e.score; }, *r) : -1.;
            };
            sign = score(a) >= score(b) ? 1 : -1;
        }
        return measure(m, edges, sign, consume);
    };
    if (o.adaptive_refine_pass)
    {
        auto initialResult = next(false);
        if (!initialResult)
            return;
        Geometry adjusted;
        if (auto l = std::get_if<MetrologyLineResult>(&*initialResult))
            adjusted = l->segment;
        else
        {
            auto  c           = std::get<MetrologyCircleResult>(*initialResult).circle;
            auto &base        = std::get<Circle2d>(initial);
            c.start_angle_rad = base.start_angle_rad + transform.rotationRad();
            c.end_angle_rad   = base.end_angle_rad + transform.rotationRad();
            adjusted          = c;
        }
        m.regions = place(adjusted, o, {}, m.clockwise);
        edges     = scan();
    }
    for (int i = 0; i < o.num_instances; ++i)
    {
        auto r = next(true);
        if (!r)
            break;
        if (auto line = std::get_if<MetrologyLineResult>(&*r))
            m.lines.push_back(std::move(*line));
        else
            m.circles.push_back(std::get<MetrologyCircleResult>(std::move(*r)));
    }
}
} // namespace

struct MetrologyModel::Impl
{
    cv::Size                 size;
    Transform2D              transform;
    std::vector<Measurement> objects;

    void invalidate() noexcept
    {
        for (auto &m : objects)
        {
            m.regions.clear();
            m.lines.clear();
            m.circles.clear();
        }
    }
};

MetrologyModel::MetrologyModel()
    : impl_(std::make_unique<Impl>())
{
}

MetrologyModel::~MetrologyModel()                                     = default;
MetrologyModel::MetrologyModel(MetrologyModel &&) noexcept            = default;
MetrologyModel &MetrologyModel::operator=(MetrologyModel &&) noexcept = default;

void MetrologyModel::setImageSize(cv::Size size)
{
    impl_->invalidate();
    impl_->size = size;
}

int MetrologyModel::addLineMeasure(Point2d a, Point2d b, const MetrologyObjectParams &o)
{
    if (a == b || !std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y)
        || !(o.measure_distance > 0) || o.num_measures == 1)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid line caliper placement");
    impl_->objects.push_back({
        Segment2d{a, b},
        o
    });
    return int(impl_->objects.size() - 1);
}

int MetrologyModel::addCircleMeasure(Point2d p, double r, const MetrologyObjectParams &o, double start, double end,
                                     bool cw)
{
    bool closed = std::abs(end - start) >= tau - 1e-10 || start == end;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(r) || !std::isfinite(end - start)
        || !(r > 0 && o.measure_distance > 0) || (o.num_measures > 0 && o.num_measures < (closed ? 3 : 4)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid circle caliper placement");
    impl_->objects.push_back({
        Circle2d{p, r, start, end, closed},
        o, cw
    });
    return int(impl_->objects.size() - 1);
}

void MetrologyModel::align(const Transform2D &t)
{
    if (!t.isFinite() || !t.isRigid())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Calipers require a finite rigid transform");
    impl_->invalidate();
    impl_->transform = t;
}

void MetrologyModel::apply(const cv::Mat &im)
{
    impl_->invalidate();
    if (!impl_->size.empty() && im.size() != impl_->size)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image differs from model size");
    try
    {
        MeasurementFrame frame(im);
        for (auto &m : impl_->objects)
            applyObject(m, frame.channel(m.options.channel_mode), m.reference, impl_->transform);
    }
    catch (...)
    {
        impl_->invalidate();
        throw;
    }
}

std::vector<MeasureRectangle2> MetrologyModel::measureRegions(int i) const
{
    const auto &m = impl_->objects.at(i);
    return m.regions.empty() ? place(m.reference, m.options, impl_->transform, m.clockwise) : m.regions;
}

std::vector<MetrologyLineResult> MetrologyModel::lineResults(int i) const
{
    return impl_->objects.at(i).lines;
}

std::vector<MetrologyCircleResult> MetrologyModel::circleResults(int i) const
{
    return impl_->objects.at(i).circles;
}
} // namespace irt::vision

namespace irt {
CircleGauge::CircleGauge(cv::Point2d center, double radius, vision::MetrologyObjectParams options,
                         double start_angle, double end_angle, vision::OffsetRange search)
    : center_(center), radius_(radius), start_(start_angle), end_(end_angle), options_(options), search_(search)
{
    vision::MetrologyModel{}.addCircleMeasure(center, radius, options, start_, end_);
    if (options.num_instances != 1 || options.num_measures < 0 || !std::isfinite(options.measure_distance)
        || !(options.measure_threshold >= 0 && std::isfinite(options.measure_threshold))
        || !(options.measure_length2 >= 0 && std::isfinite(options.measure_length2))
        || !(options.min_score >= 0 && options.min_score <= 1))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid single circle gauge options");
    vision::MeasurePosParams p;
    p.sigma = options.measure_sigma;
    p.sample_step = options.sample_step;
    p.subpixel_mode = options.subpixel_mode;
    const double margin = vision::peakMargin(p);
    if (search)
    {
        auto [lo, hi] = *search;
        if (!(lo >= 0 && lo < hi && std::isfinite(hi)) || options.adaptive_refine_pass)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected increasing finite radii and a fixed scan");
        const double reach = std::max(radius - lo, hi - radius);
        options_.measure_length1 = std::ceil((reach + margin) / p.sample_step) * p.sample_step;
    }
    if (!(options_.measure_length1 >= margin && std::isfinite(options_.measure_length1)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Caliper too short for peak detection");
}

CircleMeasurement CircleGauge::measure(const cv::Mat &image, const vision::Transform2D &pose, bool diagnostics) const
{
    if (!pose.isFinite() || !pose.isRigid())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Calipers require a finite rigid transform");
    CircleMeasurement result;
    const bool closed = std::abs(end_ - start_) >= vision::tau - 1e-10 || start_ == end_;
    vision::Measurement m{vision::Circle2d{center_, radius_, start_, end_, closed}, options_};
    if (search_)
        m.offsets = {search_->first - radius_, search_->second - radius_};
    if (diagnostics)
        m.candidates = &result.candidates;
    vision::applyObject(m, vision::extractSingleChannel8U(image, options_.channel_mode), m.reference, pose);
    result.sample_count          = m.regions.size();
    result.observable_count      = m.observable;
    result.inlier_count          = m.support;
    result.out_of_bounds_count   = m.out_of_bounds_count;
    result.low_contrast_count    = m.low_contrast_count;
    result.subpixel_failed_count = m.subpixel_failed_count;
    if (diagnostics)
        result.geometry = std::move(m.regions);
    if (m.circles.empty())
        result.reason = m.observable < 3 ? "outside_image" : m.failure;
    else
        result.value = std::move(m.circles.front());
    return result;
}
LineGauge::LineGauge(cv::Point2d start, cv::Point2d end, vision::MetrologyObjectParams options)
    : start_(start), end_(end), options_(options)
{
    vision::MetrologyModel{}.addLineMeasure(start, end, options);
    vision::MeasurePosParams p;
    p.sigma = options.measure_sigma;
    p.sample_step = options.sample_step;
    p.subpixel_mode = options.subpixel_mode;
    if (options.num_instances != 1 || options.num_measures < 0 || !std::isfinite(options.measure_distance)
        || !(options.measure_threshold >= 0 && std::isfinite(options.measure_threshold))
        || !(options.measure_length2 >= 0 && std::isfinite(options.measure_length2))
        || !(options.measure_length1 >= vision::peakMargin(p) && std::isfinite(options.measure_length1))
        || !(options.min_score >= 0 && options.min_score <= 1))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid single line gauge options");
}

LinearMeasurement LineGauge::measure(const cv::Mat &image, const vision::Transform2D &pose) const
{
    if (!pose.isFinite() || !pose.isRigid())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Calipers require a finite rigid transform");
    vision::Measurement m{vision::Segment2d{start_, end_}, options_};
    vision::applyObject(m, vision::extractSingleChannel8U(image, options_.channel_mode), m.reference, pose);
    LinearMeasurement result;
    result.sample_count          = m.regions.size();
    result.inlier_count          = m.support;
    result.out_of_bounds_count   = m.out_of_bounds_count;
    result.low_contrast_count    = m.low_contrast_count;
    result.subpixel_failed_count = m.subpixel_failed_count;
    if (m.lines.empty())
    {
        result.reason = m.observable < 2 ? "outside_image" : m.failure;
        return result;
    }
    result.line = std::move(m.lines.front());
    const auto &segment = result.line->segment;
    const auto direction = pose.apply(end_) - pose.apply(start_);
    const auto delta = (segment.start + segment.end) * .5 - pose.apply((start_ + end_) * .5);
    result.value = direction.cross(delta) / cv::norm(direction);
    result.edges = result.line->used_edges;
    return result;
}

LinearMeasurement DistanceGauge::measure(const cv::Mat &image, const vision::Transform2D &pose) const
{
    return vision::MeasurementFrame(image).distance(*this, pose);
}

LinearMeasurement vision::MeasurementFrame::distance(const DistanceGauge &gauge, const Transform2D &pose)
{
    auto a = gauge.first.measure(channel(gauge.first.options().channel_mode), pose);
    if (!a.valid()) return a;
    auto b = gauge.second.measure(channel(gauge.second.options().channel_mode), pose);
    if (!b.valid()) return b;
    const auto midpoint = (a.line->segment.start + a.line->segment.end) * .5;
    LinearMeasurement result;
    result.value = std::abs(b.line->nx * midpoint.x + b.line->ny * midpoint.y - b.line->dist);
    result.sample_count          = a.sample_count + b.sample_count;
    result.inlier_count          = a.inlier_count + b.inlier_count;
    result.out_of_bounds_count   = a.out_of_bounds_count + b.out_of_bounds_count;
    result.low_contrast_count    = a.low_contrast_count + b.low_contrast_count;
    result.subpixel_failed_count = a.subpixel_failed_count + b.subpixel_failed_count;
    result.edges = std::move(a.edges);
    result.edges.insert(result.edges.end(), b.edges.begin(), b.edges.end());
    return result;
}

LinearMeasurement WidthGauge::measure(const cv::Mat &image, const vision::Transform2D &pose) const
{
    const auto &o = axis.options();
    vision::MetrologyModel model;
    model.align(pose);
    auto id = model.addLineMeasure(axis.start(), axis.end(), o);
    const auto gray = vision::extractSingleChannel8U(image, o.channel_mode);
    vision::MeasurePairsParams p;
    p.sigma = o.measure_sigma;
    p.sample_step = o.sample_step;
    p.threshold = o.measure_threshold;
    p.subpixel_mode = o.subpixel_mode;
    p.contrast_normalized = o.contrast_normalized;
    p.transition = bright ? vision::PairTransition::PositiveStrongest : vision::PairTransition::NegativeStrongest;
    LinearMeasurement result;
    std::vector<double> widths;
    const vision::EdgeFilter filter(p);
    for (const auto &region : model.measureRegions(id))
    {
        ++result.sample_count;
        const vision::CaliperHandle handle(region, gray.size(), p.sample_step);
        const auto pairs = vision::scanPairs(handle, gray, filter).pairs;
        if (pairs.size() != 1) continue;
        widths.push_back(pairs.front().intra_distance);
        result.edges.push_back(pairs.front().first.position);
        result.edges.push_back(pairs.front().second.position);
    }
    result.inlier_count = widths.size();
    if (widths.empty() || widths.size() < result.sample_count * o.min_score)
        result.reason = "insufficient_pairs";
    else
    {
        std::sort(widths.begin(), widths.end());
        result.value = .5 * (widths[(widths.size() - 1) / 2] + widths[widths.size() / 2]);
    }
    return result;
}
} // namespace irt
