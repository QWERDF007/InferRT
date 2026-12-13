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

// Only the sampled scene and pose change between candidates of one search.
struct Linearization
{
    struct Tangent
    {
        Point2d            d;
        double             value;
        cv::Vec<double, 5> j;
    };

    std::vector<Tangent>   points;
    cv::Matx<double, 5, 5> inv;
    cv::Vec<double, 5> jt = cv::Vec<double, 5>::all(0), j1 = jt;
    double st = 0, vt = 0;

    Linearization(const Level &level, bool rotate)
    {
        points.reserve(cv::countNonZero(level.mask));
        double stt = 0;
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
                st += t;
                stt += t * t;
                jt += j * t;
                j1 += j;
            }
        if (points.size() < 6)
            return;
        vt = stt - st * st / double(points.size());
        if (!rotate)
            h(2, 2) = 1;
        inv = h.inv(cv::DECOMP_SVD);
    }

    void refine(Pose &p, const cv::Mat &scene, Range angles, bool absolute) const
    {
        const double n = double(points.size());
        if (vt <= 0)
            return;
        for (int iter = 0; iter < 13; ++iter)
        {
            double             si = 0, sii = 0, sti = 0;
            auto               rot = Transform2D::fromRigid(p.angle, 0, 0);
            cv::Vec<double, 5> ji = cv::Vec<double, 5>::all(0);
            for (auto &pt : points)
            {
                auto q   = p.center + rot.apply(pt.d);
                auto val = sample(scene, q);
                si += val;
                sii += val * val;
                sti += pt.value * val;
                ji += pt.j * val;
            }
            auto vi = sii - si * si / n, cov = sti - st * si / n;
            if (vi <= 0 || std::abs(cov) < 1e-12)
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
};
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
        for (auto &l : models)
            l.pixels = extractSingleChannel8U(l.pixels, p.channel_mode);
        validateLevels();
    }

    void validateLevels()
    {
        size_t valid = 0;
        for (const auto &level : models)
        {
            double lo, hi;
            cv::minMaxLoc(level.pixels, &lo, &hi, nullptr, nullptr, level.mask);
            if (cv::countNonZero(level.mask) < 8 || lo == hi)
                break;
            ++valid;
        }
        require(valid > 0, "NCC template requires eight active pixels and nonzero variance");
        models.resize(valid);
        r.num_levels = int(valid);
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
    require(!v.models.empty() && v.models.size() <= 10, "Invalid NCC pyramid depth");
    v.r = {int(v.models.size()),       v.p.angle_start_rad, v.p.angle_extent_rad,
           double(f["resolved_step"]), v.d.origin,          v.d.box};
    require(v.r.angle_step_rad > 0 && std::isfinite(v.r.angle_step_rad), "Invalid NCC angle step");
    v.validateLevels();
    return m;
}

struct NccModel::Scene
{
    cv::Size size;
    std::vector<cv::Mat> imgs, sq;

    Scene(const cv::Mat &image, const Impl &model, int levels)
        : size(image.size()), imgs(pyramid(extractSingleChannel8U(image, model.p.channel_mode), levels))
    {
        sq.reserve(levels);
        for (auto &img : imgs)
        {
            img.convertTo(img, CV_32F);
            sq.push_back(img.mul(img));
        }
    }
};

std::shared_ptr<const NccModel::Scene> NccModel::prepareScene(const cv::Mat &image) const
{
    require(bool(impl_), "Empty NCC model");
    return std::make_shared<const Scene>(image, *impl_, impl_->r.num_levels);
}

std::vector<NccMatchResult> NccModel::find(const cv::Mat &image, const NccModelFindParams &p, const cv::Mat &mask) const
{
    require(bool(impl_), "Empty NCC model");
    auto &m = *impl_;
    auto &r = m.r;
    int   n = p.num_levels ? std::min(p.num_levels, r.num_levels) : r.num_levels;
    require(n > 0 && p.min_level != 0 && p.min_level >= -n && p.min_level <= n, "Invalid levels");
    return findScene(Scene(image, m, n), p, mask);
}

std::vector<NccMatchResult> NccModel::findScene(const Scene &scene, const NccModelFindParams &p,
                                               const cv::Mat &mask) const
{
    const auto &m = *impl_;
    const auto &r = m.r;
    const auto &imgs = scene.imgs;
    const auto &sq = scene.sq;
    const int n = static_cast<int>(imgs.size());
    bool   absolute = m.p.metric == NccMetric::IgnoreGlobalPolarity;
    Range  angles{std::max(r.angle_start_rad, p.angle_start_rad),
                  std::min(r.angle_start_rad + r.angle_extent_rad, p.angle_start_rad + p.angle_extent_rad),
                  r.angle_step_rad};
    Search cfg{
        angles,        {1, 1, 1},
                n - 1,        std::abs(p.min_level) - 1, p.num_matches,  p.min_score,
        p.max_overlap, p.overlap_metric, p.timeout_ms, p.max_parallelism,         p.min_level < 0, p.exclude};
    // A fixed angle and scale produce one coarse job. The finer levels and refinement
    // run serially. Parallel angle sweeps must never mutate this per-call slot.
    std::optional<Pattern> fixed;
    int fixedLevel = -1;
    auto response = [&](int l, double a, double, cv::Rect box)
    {
        if (angles.lo != angles.hi || a != angles.lo)
            return Pattern(m.models[l], a).response(imgs[l], sq[l], box, absolute);
        if (!fixed || fixedLevel != l)
        {
            fixed.emplace(m.models[l], a);
            fixedLevel = l;
        }
        return fixed->response(imgs[l], sq[l], box, absolute);
    };
    std::optional<Linearization> linearization;
    auto poses = search(
        m.d, cfg, scene.size, mask, response,
        [&](Pose &pose, int level)
        {
            if (!level && p.sub_pixel == NccSubPixel::QuadraticInterpolation)
                quadraticPeak(pose, angles, {1, 1, 1}, [&](double theta, double, cv::Rect box)
                              { return response(0, theta, 1, box); });
            else if (!level && p.sub_pixel == NccSubPixel::InverseCompositionalGN && pose.score < .999999)
            {
                if (!linearization)
                {
                    fixed.reset();
                    linearization.emplace(m.models[0], angles.hi > angles.lo);
                }
                linearization->refine(pose, imgs[0], angles, absolute);
            }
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
