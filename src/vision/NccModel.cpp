#include "priv/GradientKernel.hpp"
#include "priv/PoseSearch.hpp"

#include <inferrt/vision/NccModel.hpp>

namespace irt::vision {
using namespace matching;

namespace {
void save(cv::FileStorage &f, const NccModelCreateParams &p)
{
    f << "num_levels" << p.num_levels;
    f << "angle_start_rad" << p.angle_start_rad;
    f << "angle_extent_rad" << p.angle_extent_rad;
    f << "angle_step_rad" << p.angle_step_rad;
    f << "metric" << int(p.metric);
    f << "channel_mode" << int(p.channel_mode);
}

NccModelCreateParams load(const cv::FileStorage &f)
{
    NccModelCreateParams p;
    p.num_levels       = static_cast<decltype(p.num_levels)>(double(f["num_levels"]));
    p.angle_start_rad  = static_cast<decltype(p.angle_start_rad)>(double(f["angle_start_rad"]));
    p.angle_extent_rad = static_cast<decltype(p.angle_extent_rad)>(double(f["angle_extent_rad"]));
    p.angle_step_rad   = static_cast<decltype(p.angle_step_rad)>(double(f["angle_step_rad"]));
    p.metric           = static_cast<decltype(p.metric)>(int(f["metric"]));
    p.channel_mode     = static_cast<decltype(p.channel_mode)>(int(f["channel_mode"]));
    return p;
}

struct Pattern
{
    cv::Mat   weights, centered;
    cv::Point offset;
    double    energy, count;

    Pattern(const Level &level, double a)
    {
        auto                     m = cv::getRotationMatrix2D(level.anchor, -a * 180 / CV_PI, 1);
        std::vector<cv::Point2f> corners{
            {                           0,                            0},
            {float(level.pixels.cols - 1),                            0},
            {                           0, float(level.pixels.rows - 1)},
            {float(level.pixels.cols - 1), float(level.pixels.rows - 1)}
        };
        cv::transform(corners, corners, m);
        auto b = cv::boundingRect(corners);
        offset = b.tl() - level.anchor;
        m.at<double>(0, 2) -= b.x;
        m.at<double>(1, 2) -= b.y;
        cv::Mat value, mask;
        cv::warpAffine(level.pixels, value, m, b.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::warpAffine(level.mask, mask, m, b.size(), cv::INTER_NEAREST);
        mask.convertTo(weights, CV_32F, 1. / 255);
        count = cv::sum(weights)[0];
        value.convertTo(centered, CV_32F);
        centered = (centered - cv::mean(centered, mask)[0]).mul(weights);
        energy   = centered.dot(centered);
    }

    cv::Mat response(const cv::Mat &image, const cv::Mat &sq, cv::Rect r, bool absolute) const
    {
        cv::Mat out(r.size(), CV_32F, cv::Scalar(-2));
        auto    roi = r & cv::Rect(-offset.x, -offset.y, image.cols - weights.cols + 1, image.rows - weights.rows + 1);
        if (roi.empty() || energy <= 0)
            return out;
        auto area = cv::Rect(roi.tl() + offset, cv::Size(roi.width + weights.cols - 1, roi.height + weights.rows - 1));
        cv::Mat cross, sum, sum2;
        cv::matchTemplate(image(area), centered, cross, cv::TM_CCORR);
        cv::matchTemplate(image(area), weights, sum, cv::TM_CCORR);
        cv::matchTemplate(sq(area), weights, sum2, cv::TM_CCORR);
        auto dest = out(cv::Rect(roi.tl() - r.tl(), roi.size()));
        for (int y = 0; y < roi.height; ++y)
            nccKernel()(dest.ptr<float>(y), cross.ptr<float>(y), sum.ptr<float>(y), sum2.ptr<float>(y), roi.width,
                        count, energy, absolute);
        return out;
    }
};

void refineNcc(Pose &p, const Level &level, const cv::Mat &scene, NccSubPixel mode, Range angles, bool absolute)
{
    if (mode == NccSubPixel::None || p.score >= .999999)
        return;
    const bool rotate = angles.hi > angles.lo;

    struct Tangent
    {
        Point2d            d;
        double             value;
        cv::Vec<double, 5> j;
    };

    std::vector<Tangent>   points;
    cv::Matx<double, 5, 5> h = cv::Matx<double, 5, 5>::zeros();
    for (int y = 1; y + 1 < level.pixels.rows; ++y)
        for (int x = 1; x + 1 < level.pixels.cols; ++x)
        {
            if (!level.mask.at<uchar>(y, x))
                continue;
            Point2d            d(x - level.anchor.x, y - level.anchor.y);
            double             t  = level.pixels.at<uchar>(y, x),
                               gx = .5 * (level.pixels.at<uchar>(y, x + 1) - level.pixels.at<uchar>(y, x - 1)),
                               gy = .5 * (level.pixels.at<uchar>(y + 1, x) - level.pixels.at<uchar>(y - 1, x));
            cv::Vec<double, 5> j(gx, gy, rotate ? -gx * d.y + gy * d.x : 0, t, 1);
            points.push_back({d, t, j});
            h += j * j.t();
        }
    if (!rotate)
        h(2, 2) = 1;
    auto   inv = h.inv(cv::DECOMP_SVD);
    double n   = double(points.size());
    if (n < 6)
        return;
    for (int iter = 0; iter < 13; ++iter)
    {
        double             st = 0, si = 0, stt = 0, sii = 0, sti = 0;
        auto               rot = Transform2D::fromRigid(p.angle, 0, 0);
        cv::Vec<double, 5> jt = cv::Vec<double, 5>::all(0), ji = jt, j1 = jt;
        for (auto &pt : points)
        {
            auto q   = p.center + rot.apply(pt.d);
            auto val = sample(scene, q);
            st += pt.value;
            si += val;
            stt += pt.value * pt.value;
            sii += val * val;
            sti += pt.value * val;
            jt += pt.j * pt.value;
            ji += pt.j * val;
            j1 += pt.j;
        }
        auto vt = stt - st * st / n, vi = sii - si * si / n, cov = sti - st * si / n;
        if (vt <= 0 || vi <= 0 || std::abs(cov) < 1e-12)
            break;
        double gain = cov / vt, offset = (si - gain * st) / n;
        double score = cov / std::sqrt(vt * vi);
        p.score      = std::clamp(absolute ? std::abs(score) : score, -1., 1.);
        if (iter == 12)
            break;
        auto delta = inv * ((ji - offset * j1) / gain - jt);
        if (std::hypot(delta[0], delta[1]) + std::abs(delta[2]) < 1e-5)
            break;
        p.angle = std::clamp(p.angle - delta[2], angles.lo, angles.hi);
        p.center -= Transform2D::fromRigid(p.angle, 0, 0).apply({delta[0], delta[1]});
    }
}
} // namespace

struct NccModel::Impl
{
    Domain                 d;
    NccModelCreateParams   p;
    NccModelResolvedParams r;
    std::vector<Level>     models;

    Impl() = default;

    Impl(Domain dom, NccModelCreateParams opts)
        : d(std::move(dom))
        , p(opts)
    {
        require(p.angle_extent_rad >= 0 && p.angle_step_rad >= 0, "Invalid training angle range");
        r      = {levelCount(d.pixels.size(), p.num_levels), p.angle_start_rad, p.angle_extent_rad,
                  angleStep(d.radius, p.angle_step_rad),     d.origin,          d.box};
        models = levels(d, r.num_levels);
        for (auto &l : models) l.pixels = extractSingleChannel8U(l.pixels, p.channel_mode);
        cv::Scalar mean, sd;
        cv::meanStdDev(models.front().pixels, mean, sd, d.mask);
        require(sd[0] > 0, "Constant NCC model");
    }
};

NccModel::NccModel()                                = default;
NccModel::~NccModel()                               = default;
NccModel::NccModel(const NccModel &)                = default;
NccModel &NccModel::operator=(const NccModel &)     = default;
NccModel::NccModel(NccModel &&) noexcept            = default;
NccModel &NccModel::operator=(NccModel &&) noexcept = default;

bool NccModel::empty() const noexcept
{
    return !impl_;
}

NccModelResolvedParams NccModel::resolvedParams() const
{
    require(bool(impl_), "Empty matching model");
    return impl_->r;
}

NccModel NccModel::create(const cv::Mat &image, const cv::Mat &mask, const NccModelCreateParams &p)
{
    NccModel m;
    m.impl_ = std::make_shared<Impl>(Domain(image, mask), p);
    return m;
}

std::vector<std::uint8_t> NccModel::serialize() const
{
    require(bool(impl_), "Empty matching model");
    auto f = writer("NccModel1", impl_->d);
    save(f, impl_->p);
    f << "resolved_step" << impl_->r.angle_step_rad << "levels" << "[";
    for (auto &l : impl_->models) f << "{" << "pixels" << l.pixels << "mask" << l.mask << "anchor" << l.anchor << "}";
    f << "]";
    auto s = f.releaseAndGetString();
    return {s.begin(), s.end()};
}

NccModel NccModel::deserialize(std::span<const std::uint8_t> bytes)
{
    auto     f = reader(bytes, "NccModel1");
    NccModel m;
    auto     decoded = std::make_shared<Impl>();
    m.impl_          = decoded;
    auto &v          = *decoded;
    v.d              = readDomain(f);
    v.p              = load(f);
    for (auto row : f["levels"])
    {
        Level l;
        row["pixels"] >> l.pixels;
        row["mask"] >> l.mask;
        row["anchor"] >> l.anchor;
        require(l.pixels.type() == CV_8UC1 && !l.pixels.empty() && l.mask.type() == CV_8UC1
                    && l.mask.size() == l.pixels.size(),
                "Invalid NCC pyramid");
        v.models.push_back(std::move(l));
    }
    require(!v.models.empty(), "Empty NCC pyramid");
    v.r = {int(v.models.size()),       v.p.angle_start_rad, v.p.angle_extent_rad,
           double(f["resolved_step"]), v.d.origin,          v.d.box};
    return m;
}

std::vector<NccMatchResult> NccModel::find(const cv::Mat &image, const NccModelFindParams &p, const cv::Mat &mask) const
{
    require(bool(impl_), "Empty NCC model");
    auto &m = *impl_;
    auto &r = m.r;
    int   n = p.num_levels ? std::min(p.num_levels, r.num_levels) : r.num_levels;
    require(n > 0 && p.min_level != 0, "Invalid levels");
    auto                 imgs = pyramid(extractSingleChannel8U(image, m.p.channel_mode), n);
    std::vector<cv::Mat> sq;
    for (auto &img : imgs)
    {
        img.convertTo(img, CV_32F);
        sq.push_back(img.mul(img));
    }
    bool   absolute = m.p.metric == NccMetric::IgnoreGlobalPolarity;
    Range  angles{std::max(r.angle_start_rad, p.angle_start_rad),
                  std::min(r.angle_start_rad + r.angle_extent_rad, p.angle_start_rad + p.angle_extent_rad),
                  r.angle_step_rad};
    Search cfg{
        angles,        {1, 1, 1},
                n - 1,        std::abs(p.min_level) - 1, p.num_matches,  p.min_score,
        p.max_overlap, p.overlap_metric, p.timeout_ms, p.max_parallelism,         p.min_level < 0
    };
    auto poses = search(
        m.d, cfg, image.size(), mask, [&](int l, double a, double, cv::Rect box)
        { return Pattern(m.models[l], a).response(imgs[l], sq[l], box, absolute); },
        [&](Pose &pose, int level)
        {
            if (!level && p.sub_pixel == NccSubPixel::QuadraticInterpolation)
                quadraticPeak(pose, angles, {1, 1, 1}, [&](double theta, double, cv::Rect box)
                              { return Pattern(m.models[0], theta).response(imgs[0], sq[0], box, absolute); });
            else if (!level)
                refineNcc(pose, m.models[0], imgs[0], p.sub_pixel, angles, absolute);
        });
    std::vector<NccMatchResult> out;
    for (auto &q : poses)
    {
        auto t = transform(Point2d(m.d.offset + m.d.anchor), q.center, q.angle);
        out.push_back({t.apply(r.origin), q.angle, q.score, t});
    }
    return out;
}
} // namespace irt::vision
