#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/Metrology.hpp>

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
};

constexpr double tau = 2 * std::numbers::pi;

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
        const int count = o.num_measures > 0 ? o.num_measures
                                             : std::max(2, int(std::ceil(line->length() / o.measure_distance)) + 1);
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
        int count = o.num_measures > 0
                      ? o.num_measures
                      : std::max(c.closed ? 3 : 4, int(std::ceil(c.radius * arc / o.measure_distance)));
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
    if (pts.size() < (circle ? 3u : 2u))
        return {};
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
    if (!fit())
        return {};
    const auto &in    = circle ? c->inlier_indices : l->inlier_indices;
    double      score = double(in.size()) / m.regions.size();
    if (score < o.min_score)
        return {};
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
    auto scan = [&]()
    {
        std::vector<Detected> detections;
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
        for (std::size_t i = 0; i < m.regions.size(); ++i)
            for (auto &edge : measurePos(gray, m.regions[i], p)) detections.push_back({edge, i});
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
    impl_->size = size;
}

int MetrologyModel::addLineMeasure(Point2d a, Point2d b, const MetrologyObjectParams &o)
{
    if (a == b || !(o.measure_distance > 0) || o.num_measures == 1)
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
    if (!(r > 0 && o.measure_distance > 0) || (o.num_measures > 0 && o.num_measures < (closed ? 3 : 4)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid circle caliper placement");
    impl_->objects.push_back({
        Circle2d{p, r, start, end, closed},
        o, cw
    });
    return int(impl_->objects.size() - 1);
}

void MetrologyModel::align(const Transform2D &t)
{
    impl_->transform = t;
}

void MetrologyModel::apply(const cv::Mat &im)
{
    if (!impl_->size.empty() && im.size() != impl_->size)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image differs from model size");
    for (auto &m : impl_->objects)
        applyObject(m, extractSingleChannel8U(im, m.options.channel_mode), m.reference, impl_->transform);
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
