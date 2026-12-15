#include "priv/GradientKernel.hpp"
#include "priv/PoseSearch.hpp"

#include <inferrt/vision/ShapeModel.hpp>

#include <numeric>

namespace irt::vision {
using namespace matching;

namespace {
void save(cv::FileStorage &f, const ShapeModelCreateParams &p)
{
    f << "num_levels" << p.num_levels;
    f << "angle_start_rad" << p.angle_start_rad;
    f << "angle_extent_rad" << p.angle_extent_rad;
    f << "angle_step_rad" << p.angle_step_rad;
    f << "scale_min" << p.scale_min;
    f << "scale_max" << p.scale_max;
    f << "scale_step" << p.scale_step;
    f << "max_features" << p.max_features;
    f << "optimization" << int(p.optimization);
    f << "metric" << int(p.metric);
    f << "channel_mode" << int(p.channel_mode);
    f << "contrast_low" << p.contrast_low;
    f << "contrast_high" << p.contrast_high;
    f << "min_component_size" << p.min_component_size;
    f << "min_contrast" << p.min_contrast;
}

ShapeModelCreateParams load(const cv::FileStorage &f)
{
    ShapeModelCreateParams p;
    p.num_levels         = static_cast<decltype(p.num_levels)>(double(f["num_levels"]));
    p.angle_start_rad    = static_cast<decltype(p.angle_start_rad)>(double(f["angle_start_rad"]));
    p.angle_extent_rad   = static_cast<decltype(p.angle_extent_rad)>(double(f["angle_extent_rad"]));
    p.angle_step_rad     = static_cast<decltype(p.angle_step_rad)>(double(f["angle_step_rad"]));
    p.scale_min          = static_cast<decltype(p.scale_min)>(double(f["scale_min"]));
    p.scale_max          = static_cast<decltype(p.scale_max)>(double(f["scale_max"]));
    p.scale_step         = static_cast<decltype(p.scale_step)>(double(f["scale_step"]));
    p.max_features       = int(f["max_features"]);
    p.optimization       = static_cast<decltype(p.optimization)>(int(f["optimization"]));
    p.metric             = static_cast<decltype(p.metric)>(int(f["metric"]));
    p.channel_mode       = static_cast<decltype(p.channel_mode)>(int(f["channel_mode"]));
    p.contrast_low       = static_cast<decltype(p.contrast_low)>(double(f["contrast_low"]));
    p.contrast_high      = static_cast<decltype(p.contrast_high)>(double(f["contrast_high"]));
    p.min_component_size = static_cast<decltype(p.min_component_size)>(double(f["min_component_size"]));
    p.min_contrast       = static_cast<decltype(p.min_contrast)>(double(f["min_contrast"]));
    return p;
}

struct Field
{
    cv::Mat x, y, m;

    Field(const cv::Mat &image, const ShapeModelCreateParams &p)
    {
        if (p.metric == ShapeMetric::IgnoreColorPolarity && image.channels() > 1)
        {
            require(image.channels() == 3 || image.channels() == 4,
                    "Color-polarity shape matching requires 1, 3 or 4 channels");
            std::vector<cv::Mat> channels;
            cv::split(image, channels);
            cv::Mat xx = cv::Mat::zeros(image.size(), CV_32F), yy = xx.clone(), xy = xx.clone();
            for (int k = 0; k < 3; ++k)
            {
                cv::Mat gx, gy;
                cv::Scharr(channels[k], gx, CV_32F, 1, 0, 1. / 16);
                cv::Scharr(channels[k], gy, CV_32F, 0, 1, 1. / 16);
                xx += gx.mul(gx);
                yy += gy.mul(gy);
                xy += gx.mul(gy);
            }
            cv::Mat phase, delta;
            cv::cartToPolar(xx - yy, 2 * xy, delta, phase);
            cv::sqrt(.5 * (xx + yy + delta), m);
            cv::polarToCart(cv::Mat(), phase * .5, x, y);
        }
        else
        {
            auto gray = extractSingleChannel8U(image, p.channel_mode);
            cv::Scharr(gray, x, CV_32F, 1, 0, 1. / 16);
            cv::Scharr(gray, y, CV_32F, 0, 1, 1. / 16);
            cv::magnitude(x, y, m);
            cv::Mat denom;
            cv::max(m, 1e-6, denom);
            cv::divide(x, denom, x);
            cv::divide(y, denom, y);
        }
    }

    void threshold(double floor)
    {
        auto weak = m < floor;
        x.setTo(0, weak);
        y.setTo(0, weak);
    }
};

struct Feature
{
    Point2d pos, normal;
};

struct Outline
{
    std::vector<Feature>              points;
    std::vector<std::vector<Point2d>> chains;
};

double peak(const cv::Mat &m, Point2d pos, Point2d normal)
{
    double l = sample(m, pos - normal), c = sample(m, pos), r = sample(m, pos + normal), curv = l - 2 * c + r;
    return curv < -.001 ? std::clamp(.5 * (l - r) / curv, -.5, .5) : 0;
}

Outline outline(const Field &f, const Level &l, const ShapeModelResolvedParams &r, const ShapeModelCreateParams &p,
                int idx)
{
    cv::Mat thin = cv::Mat::zeros(f.m.size(), CV_8U);
    for (int y = 1; y + 1 < thin.rows; ++y)
        for (int x = 1; x + 1 < thin.cols; ++x)
        {
            if (!l.mask.at<uchar>(y, x))
                continue;
            Point2d pos(x, y), n(f.x.at<float>(y, x), f.y.at<float>(y, x));
            auto    v = f.m.at<float>(y, x);
            if (v >= r.contrast_low && v >= sample(f.m, pos - n) && v >= sample(f.m, pos + n))
                thin.at<uchar>(y, x) = 255;
        }
    cv::Mat           labels, stats, centroids;
    int               count = cv::connectedComponentsWithStats(thin, labels, stats, centroids);
    std::vector<bool> good(count, false);
    for (int y = 0; y < thin.rows; ++y)
        for (int x = 0; x < thin.cols; ++x)
        {
            int id = labels.at<int>(y, x);
            if (id && stats.at<int>(id, cv::CC_STAT_AREA) >= std::max(2, r.min_component_size >> idx)
                && f.m.at<float>(y, x) >= r.contrast_high)
                good[id] = true;
        }
    Outline out;
    int     stride = p.optimization == ShapeOptimization::PointReductionHigh   ? 4
                   : p.optimization == ShapeOptimization::PointReductionMedium ? 3
                   : p.optimization == ShapeOptimization::PointReductionLow    ? 2
                                                                               : 1;
    int     cursor = 0;
    for (int y = 0; y < thin.rows; ++y)
        for (int x = 0; x < thin.cols; ++x)
        {
            if (!good[labels.at<int>(y, x)])
            {
                thin.at<uchar>(y, x) = 0;
                continue;
            }
            if (cursor++ % stride)
                continue;
            Point2d n(f.x.at<float>(y, x), f.y.at<float>(y, x)), q(x, y);
            out.points.push_back({q - Point2d(l.anchor) + peak(f.m, q, n) * n, n});
        }
    if (p.max_features > 0 && out.points.size() > size_t(p.max_features))
    {
        std::vector<Feature> selected;
        selected.reserve(p.max_features);
        for (int k = 0; k < p.max_features; ++k)
            selected.push_back(out.points[size_t(k) * out.points.size() / p.max_features]);
        out.points = std::move(selected);
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(thin, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    for (auto &chain : contours)
    {
        out.chains.emplace_back();
        for (auto &q : chain) out.chains.back().push_back(Point2d(q - l.anchor));
    }
    return out;
}

cv::Mat scoreMap(const Outline &model, const Field &f, double a, double scale, cv::Rect r, ShapeMetric metric,
                 bool border, double threshold = -2, double greediness = 0)
{
    auto accumulate = gradientKernel();
    bool global     = metric == ShapeMetric::IgnoreGlobalPolarity,
         local      = metric == ShapeMetric::IgnoreLocalPolarity || metric == ShapeMetric::IgnoreColorPolarity;
    auto rot        = Transform2D::fromRigid(a, 0, 0);

    struct Sample
    {
        cv::Point offset;
        Point2d   normal;
    };

    std::vector<Sample> taps;
    int                 count = int(model.points.size());
    taps.reserve(count);
    cv::Rect valid  = r;
    int      stride = std::max(1, int(count * .61803398875));
    while (std::gcd(stride, count) != 1) ++stride;
    for (int k = 0, i = 0; k < count; ++k, i = (i + stride) % count)
    {
        auto     &feature = model.points[i];
        cv::Point off(rot.apply(feature.pos) * scale);
        taps.push_back({off, rot.apply(feature.normal)});
        valid &= cv::Rect(-off.x, -off.y, f.x.cols, f.x.rows);
    }
    cv::Mat result(r.size(), CV_32F, cv::Scalar(-2));
    auto    active = border ? r : valid;
    for (int y = active.y; y < active.br().y; ++y)
    {
        for (int x = active.x; x < active.br().x; x += 64)
        {
            int   width = std::min(64, active.br().x - x);
            auto *dst   = result.ptr<float>(y - r.y) + x - r.x;
            std::fill_n(dst, width, 0.f);
            bool lost = false;
            for (int k = 0; k < count; ++k)
            {
                const auto &t  = taps[k];
                int         sy = y + t.offset.y, sx = x + t.offset.x;
                int         lo = 0, hi = width;
                if (border)
                {
                    lo = std::max(0, -sx);
                    hi = std::min(width, f.x.cols - sx);
                }
                if (lo < hi && sy >= 0 && sy < f.x.rows)
                    accumulate(dst + lo, f.x.ptr<float>(sy) + sx + lo, f.y.ptr<float>(sy) + sx + lo, hi - lo,
                               float(t.normal.x), float(t.normal.y), local);
                int done = k + 1;
                if (done % 16 == 0 && done < count && threshold > 0)
                {
                    double bound = threshold * count - (count - done);
                    if (greediness > 0)
                        bound = std::min(bound, done * (threshold - (1 - greediness) * (1 - threshold)));
                    if (bound > 0
                        && std::none_of(dst, dst + width, [&](float v) { return (global ? std::abs(v) : v) >= bound; }))
                    {
                        lost = true;
                        break;
                    }
                }
            }
            for (int i = 0; i < width; ++i) dst[i] = lost ? -2.f : (global ? std::abs(dst[i]) : dst[i]) / count;
        }
    }
    return result;
}

void refineShape(Pose &p, const Outline &model, const Field &f, const ShapeModelFindParams &opts, Range angles,
                 Range scales, ShapeMetric metric, double floor)
{
    if (opts.sub_pixel == ShapeSubPixel::None || p.score >= .999999)
        return;
    int  it    = opts.sub_pixel == ShapeSubPixel::LeastSquaresVeryHigh ? 20
               : opts.sub_pixel == ShapeSubPixel::LeastSquaresHigh     ? 10
                                                                       : 5;
    bool local = metric == ShapeMetric::IgnoreLocalPolarity || metric == ShapeMetric::IgnoreColorPolarity;
    for (int j = 0; j < it; ++j)
    {
        auto        rot = Transform2D::fromRigid(p.angle, 0, 0);
        cv::Matx44d h   = cv::Matx44d::zeros();
        cv::Vec4d   b(0, 0, 0, 0);
        double      sum = 0;
        for (auto &pt : model.points)
        {
            auto   n = rot.apply(pt.normal), d = rot.apply(pt.pos) * p.scale, q = p.center + d;
            int    steps = 2 * std::max(1, opts.max_deformation);
            double shift = 0, best = 0, dot = 0;
            for (int k = -steps; k <= steps; ++k)
            {
                auto   at        = q + n * (.5 * k);
                double v         = n.x * sample(f.x, at) + n.y * sample(f.y, at);
                double agreement = metric == ShapeMetric::UsePolarity ? v : std::abs(v);
                double response  = agreement >= .7 ? sample(f.m, at) * agreement : 0;
                if (response > best)
                {
                    best  = response;
                    shift = .5 * k;
                    dot   = v;
                }
            }
            if (best < floor)
                continue;
            shift += peak(f.m, q + shift * n, n);
            auto   v = cv::Vec4d(n.x, n.y, angles.hi > angles.lo ? -n.x * d.y + n.y * d.x : 0,
                                 scales.hi > scales.lo ? n.dot(d) / p.scale : 0);
            double w = 1 / std::max(1., std::abs(shift));
            h += w * v * v.t();
            b += v * (w * shift);
            sum += local ? std::abs(dot) : dot;
        }
        cv::Vec4d dx;
        cv::solve(h + cv::Matx44d::eye() * 1e-5, b, dx, cv::DECOMP_SVD);
        p.center += Point2d(dx[0], dx[1]);
        p.angle = std::clamp(p.angle + dx[2], angles.lo, angles.hi);
        p.scale = std::clamp(p.scale + dx[3], scales.lo, scales.hi);
        p.score = std::clamp((metric == ShapeMetric::IgnoreGlobalPolarity ? std::abs(sum) : sum) / model.points.size(),
                             0., 1.);
        if (cv::norm(dx) < 1e-4)
            break;
    }
}
} // namespace

struct ShapeModel::Impl
{
    Domain                   d;
    ShapeModelCreateParams   p;
    ShapeModelResolvedParams r;
    std::vector<Outline>     features;

    Impl() = default;

    Impl(Domain dom, ShapeModelCreateParams opts)
        : d(std::move(dom))
        , p(opts)
    {
        require(p.scale_min > 0 && p.scale_max >= p.scale_min && p.angle_extent_rad >= 0 && p.max_features >= 0,
                "Invalid shape training range");
        r.origin           = d.origin;
        r.bounding_box     = d.box;
        r.angle_start_rad  = p.angle_start_rad;
        r.angle_extent_rad = p.angle_extent_rad;
        r.angle_step_rad   = angleStep(d.radius, p.angle_step_rad);
        r.scale_min        = p.scale_min;
        r.scale_max        = p.scale_max;
        r.scale_step       = p.scale_step > 0 ? p.scale_step : std::clamp(1 / std::max(d.radius, 20.), .005, .05);
        auto lv            = levels(d, levelCount(d.pixels.size(), p.num_levels));
        for (int i = 0; i < int(lv.size()); ++i)
        {
            Field f(lv[i].pixels, p);
            if (!i)
            {
                std::vector<float> v;
                for (int y = 0; y < f.m.rows; ++y)
                    for (int x = 0; x < f.m.cols; ++x)
                        if (d.mask.at<uchar>(y, x))
                            v.push_back(f.m.at<float>(y, x));
                std::sort(v.begin(), v.end());
                r.min_contrast = p.min_contrast > 0 ? p.min_contrast : std::clamp(2.5 * v[v.size() / 2], 3., 20.);
                auto begin     = std::upper_bound(v.begin(), v.end(), r.min_contrast);
                require(begin != v.end(), "Template has no contrast");
                r.contrast_high      = p.contrast_high > 0
                                         ? p.contrast_high
                                         : std::max(r.min_contrast, double(begin[(v.end() - begin) * 3 / 4]) * .75);
                r.contrast_low       = p.contrast_low > 0  ? p.contrast_low
                                     : p.contrast_high > 0 ? r.contrast_high
                                                           : .5 * r.contrast_high;
                r.min_component_size = p.min_component_size > 0 ? p.min_component_size
                                                                : std::max(3, int(.05 * std::sqrt(d.mask.total())));
            }
            auto layer = outline(f, lv[i], r, p, i);
            if (layer.points.size() < 4)
                break;
            features.push_back(std::move(layer));
        }
        require(!features.empty(), "Template has no shape features");
        r.num_levels           = int(features.size());
        r.level1_feature_count = int(features.front().points.size());
    }
};

ShapeModel::ShapeModel()                                  = default;
ShapeModel::~ShapeModel()                                 = default;
ShapeModel::ShapeModel(const ShapeModel &)                = default;
ShapeModel &ShapeModel::operator=(const ShapeModel &)     = default;
ShapeModel::ShapeModel(ShapeModel &&) noexcept            = default;
ShapeModel &ShapeModel::operator=(ShapeModel &&) noexcept = default;

bool ShapeModel::empty() const noexcept
{
    return !impl_;
}

ShapeModelResolvedParams ShapeModel::resolvedParams() const
{
    require(bool(impl_), "Empty matching model");
    return impl_->r;
}

ShapeModel ShapeModel::create(const cv::Mat &image, const cv::Mat &mask, const ShapeModelCreateParams &p)
{
    ShapeModel m;
    m.impl_ = std::make_shared<Impl>(Domain(image, mask), p);
    return m;
}

std::vector<std::uint8_t> ShapeModel::serialize() const
{
    require(bool(impl_), "Empty matching model");
    auto f = writer("ShapeModel1", impl_->d);
    save(f, impl_->p);
    auto &r = impl_->r;
    f << "resolved" << std::vector<double>{r.angle_step_rad, r.scale_step,   r.contrast_low,
                                           r.contrast_high,  r.min_contrast, double(r.min_component_size)};
    f << "levels" << "[";
    for (auto &layer : impl_->features)
    {
        std::vector<cv::Vec4d> points;
        for (auto &pt : layer.points) points.emplace_back(pt.pos.x, pt.pos.y, pt.normal.x, pt.normal.y);
        f << "{" << "points" << cv::Mat(points) << "chains" << "[";
        for (auto &chain : layer.chains) f << cv::Mat(chain);
        f << "]" << "}";
    }
    f << "]";
    auto s = f.releaseAndGetString();
    return {s.begin(), s.end()};
}

ShapeModel ShapeModel::deserialize(std::span<const std::uint8_t> bytes)
{
    auto       f = reader(bytes, "ShapeModel1");
    ShapeModel m;
    auto       decoded = std::make_shared<Impl>();
    m.impl_            = decoded;
    auto &v            = *decoded;
    v.d                = readDomain(f);
    v.p                = load(f);
    auto &r            = v.r;
    r.origin           = v.d.origin;
    r.bounding_box     = v.d.box;
    r.angle_start_rad  = v.p.angle_start_rad;
    r.angle_extent_rad = v.p.angle_extent_rad;
    r.scale_min        = v.p.scale_min;
    r.scale_max        = v.p.scale_max;
    std::vector<double> a;
    f["resolved"] >> a;
    require(a.size() == 6, "Invalid resolved shape parameters");
    r.angle_step_rad     = a[0];
    r.scale_step         = a[1];
    r.contrast_low       = a[2];
    r.contrast_high      = a[3];
    r.min_contrast       = a[4];
    r.min_component_size = int(a[5]);
    for (auto row : f["levels"])
    {
        Outline layer;
        cv::Mat pts;
        row["points"] >> pts;
        require(pts.type() == CV_64FC4 && pts.total() >= 4, "Invalid shape features");
        for (auto p : cv::Mat_<cv::Vec4d>(pts))
            layer.points.push_back({
                {p[0], p[1]},
                {p[2], p[3]}
            });
        for (auto chain : row["chains"])
        {
            cv::Mat xy;
            chain >> xy;
            require(!xy.empty() && xy.type() == CV_64FC2, "Invalid shape contour");
            layer.chains.emplace_back(xy.begin<Point2d>(), xy.end<Point2d>());
        }
        v.features.push_back(std::move(layer));
    }
    require(!v.features.empty() && v.features.size() <= 10, "Invalid shape pyramid depth");
    require(r.angle_step_rad > 0 && std::isfinite(r.angle_step_rad) && r.scale_step > 0
                && std::isfinite(r.scale_step), "Invalid shape model steps");
    r.num_levels           = int(v.features.size());
    r.level1_feature_count = int(v.features.front().points.size());
    return m;
}

std::vector<std::vector<Point2d>> ShapeModel::modelContours(int level) const
{
    require(impl_ && level >= 1 && level <= impl_->r.num_levels, "Invalid contour level");
    auto   chains = impl_->features[level - 1].chains;
    double f      = 1 << (level - 1);
    auto   m      = Point2d(cv::Point(Point2d(impl_->d.anchor) / f)) - (impl_->r.origin - Point2d(impl_->d.offset)) / f;
    for (auto &chain : chains)
        for (auto &q : chain) q += m;
    return chains;
}

struct ShapeModel::Scene
{
    cv::Size size;
    int first;
    std::vector<Field> fields;

    Scene(const cv::Mat &image, const Impl &model, int levels, int bottom) : size(image.size()), first(bottom)
    {
        fields.reserve(levels - first);
        auto layers = pyramid(image, levels);
        for (int l = first; l < levels; ++l)
        {
            fields.emplace_back(layers[l], model.p);
            fields.back().threshold(model.r.min_contrast);
        }
    }
};

std::shared_ptr<const ShapeModel::Scene> ShapeModel::prepareScene(const cv::Mat &image) const
{
    require(bool(impl_), "Empty shape model");
    // For large objects compare contours at a scale that retains at least
    // 32 pixels across the short side. Never exceed the trained pyramid.
    const auto &info = impl_->r;
    double side = std::min(info.bounding_box.width, info.bounding_box.height);
    int first = 0;
    while (first + 1 < info.num_levels && side >= 64)
    {
        ++first;
        side *= .5;
    }
    return std::make_shared<const Scene>(image, *impl_, info.num_levels, first);
}

std::vector<ShapeMatchResult> ShapeModel::find(const cv::Mat &image, const ShapeModelFindParams &p,
                                               const cv::Mat &mask) const
{
    require(bool(impl_), "Empty shape model");
    auto &m = *impl_;
    auto &r = m.r;
    int   n = p.num_levels ? std::min(p.num_levels, r.num_levels) : r.num_levels;
    require(n > 0 && p.min_level != 0 && p.min_level >= -n && p.min_level <= n && p.max_deformation >= 0 && p.max_deformation <= 32 && p.greediness >= 0
                && p.greediness <= 1,
            "Invalid shape search parameters");
    return findScene(Scene(image, m, n, std::abs(p.min_level) - 1), p, mask);
}

std::vector<ShapeMatchResult> ShapeModel::findScene(const Scene &scene, const ShapeModelFindParams &p,
                                               const cv::Mat &mask) const
{
    const auto &m = *impl_;
    const auto &r = m.r;
    const auto &fields = scene.fields;
    const int n = scene.first + static_cast<int>(fields.size());
    Range a{std::max(r.angle_start_rad, p.angle_start_rad),
            std::min(r.angle_start_rad + r.angle_extent_rad, p.angle_start_rad + p.angle_extent_rad), r.angle_step_rad},
        s{std::max(r.scale_min, p.scale_min), std::min(r.scale_max, p.scale_max), r.scale_step};
    Search cfg{a,
               s,
               n - 1,
               scene.first,
               p.num_matches,
               p.min_score,
               p.max_overlap,
               p.overlap_metric,
               p.timeout_ms,
               p.max_parallelism,
               p.min_level < 0, p.exclude};
    auto   poses = search(
        m.d, cfg, scene.size, mask,
        [&](int l, double angle, double scale, cv::Rect roi)
        {
            return scoreMap(m.features[l], fields[l - scene.first], angle, scale, roi, m.p.metric, p.border_shape_models,
                            p.min_score - (l ? .28 : .025), p.greediness);
        },
        [&](Pose &pose, int l)
        {
            const double factor = 1 << l;
            pose.center *= 1. / factor;
            if (p.sub_pixel == ShapeSubPixel::Interpolation)
                quadraticPeak(pose, a, s,
                              [&](double theta, double scale, cv::Rect box)
                              {
                                  return scoreMap(m.features[l], fields[l - scene.first], theta, scale, box, m.p.metric,
                                                  p.border_shape_models);
                              });
            else
                refineShape(pose, m.features[l], fields[l - scene.first], p, a, s, m.p.metric, r.min_contrast);

            // pyrDown samples pixel centers at multiples of two. The template
            // anchor is rounded separately at each level by matching::levels.
            const Point2d anchor(m.d.anchor);
            const auto delta = anchor - Point2d(cv::Point(anchor / factor)) * factor;
            pose.center = pose.center * factor + Transform2D::fromRigid(pose.angle, 0, 0).apply(delta) * pose.scale;
        });
    std::vector<ShapeMatchResult> out;
    for (auto &q : poses)
    {
        auto sim = transform(Point2d(m.d.offset + m.d.anchor), q.center, q.angle, q.scale);
        auto c   = sim.apply(r.origin);
        out.push_back({c, q.angle, q.scale, q.score, transform(r.origin, c, q.angle), sim});
    }
    return out;
}
} // namespace irt::vision
