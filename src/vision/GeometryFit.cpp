#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/GeometryFit.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <random>

namespace irt::vision {
namespace {
using Points  = std::span<const Point2d>;
using Weights = std::vector<double>;

Weights sampleWeights(std::size_t size, int maximum, int clip, int minimum)
{
    if (clip < 0 || (maximum != -1 && maximum < minimum))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid fit point selection");
    Weights   w(size, 0);
    const int available = int(size) - 2 * clip;
    if (available < minimum)
        return w;
    const int n = maximum == -1 ? available : std::min(maximum, available);
    for (int j = 0; j < n; ++j) w[clip + j * (available - 1) / (n - 1)] = 1;
    return w;
}

struct Line
{
    Point2d normal;
    double  dist;

    double residual(Point2d p) const
    {
        return normal.dot(p) - dist;
    }
};

struct Circle
{
    Point2d center;
    double  radius;

    double residual(Point2d p) const
    {
        return cv::norm(p - center) - radius;
    }
};

std::optional<Line> tls(Points pts, const Weights &w)
{
    Point2d mean{};
    double  sum = std::accumulate(w.begin(), w.end(), 0.0);
    if (sum <= 0)
        return {};
    for (std::size_t i = 0; i < w.size(); ++i) mean += w[i] * pts[i];
    mean /= sum;
    double xx = 0, yy = 0, xy = 0;
    for (std::size_t i = 0; i < w.size(); ++i)
    {
        const auto p = pts[i] - mean;
        xx += w[i] * p.x * p.x;
        yy += w[i] * p.y * p.y;
        xy += w[i] * p.x * p.y;
    }
    if (xx + yy == 0)
        return {};
    double  a = 0.5 * std::atan2(2 * xy, xx - yy);
    Point2d n{-std::sin(a), std::cos(a)};
    return Line{n, n.dot(mean)};
}

std::optional<Circle> hyperCircle(Points pts, const Weights &w)
{
    double sum = std::accumulate(w.begin(), w.end(), 0.0);
    if (sum <= 0)
        return {};
    Point2d mean{};
    for (std::size_t i = 0; i < w.size(); ++i) mean += w[i] * pts[i];
    mean /= sum;
    double scale = 0;
    for (std::size_t i = 0; i < w.size(); ++i)
        if (w[i])
            scale = std::max(scale, cv::norm(pts[i] - mean));
    if (!scale)
        return {};
    cv::Matx44d scatter = cv::Matx44d::zeros();
    double      zbar    = 0;
    for (std::size_t i = 0; i < w.size(); ++i)
    {
        auto      p = (pts[i] - mean) / scale;
        double    z = p.dot(p), weight = w[i] / sum;
        cv::Vec4d row(z, p.x, p.y, 1);
        scatter += weight * row * row.t();
        zbar += weight * z;
    }
    cv::Matx44d q;
    cv::Vec4d   eig;
    cv::eigen(scatter, eig, q);
    cv::Vec4d a;
    if (eig[2] < 1e-14 * eig[0])
        return {};
    if (eig[3] <= 1e-14 * eig[0])
        a = cv::Vec4d(q(3, 0), q(3, 1), q(3, 2), q(3, 3));
    else
    {
        cv::Matx44d root
            = q.t() * cv::Matx44d::diag({std::sqrt(eig[0]), std::sqrt(eig[1]), std::sqrt(eig[2]), std::sqrt(eig[3])})
            * q;
        const cv::Matx44d hinv(0, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 0, 0.5, 0, 0, -2 * zbar);
        cv::Matx44d       v;
        cv::Vec4d         e;
        cv::eigen(root * hinv * root, e, v);
        int j = 3;
        while (j >= 0 && e[j] <= 0) --j;
        if (j < 0)
            return {};
        a = root.inv(cv::DECOMP_SVD) * cv::Vec4d(v(j, 0), v(j, 1), v(j, 2), v(j, 3));
    }
    if (std::abs(a[0]) < 1e-12)
        return {};
    Point2d center{-a[1] / (2 * a[0]), -a[2] / (2 * a[0])};
    double  rr = center.dot(center) - a[3] / a[0];
    if (!(rr > 0))
        return {};
    return Circle{mean + scale * center, scale * std::sqrt(rr)};
}

void geometric(Points pts, const Weights &w, Circle &c)
{
    double damping = 0.001;
    for (int j = 0; j < 30; ++j)
    {
        cv::Matx33d h = cv::Matx33d::zeros();
        cv::Vec3d   g{0, 0, 0};
        double      cost = 0;
        for (std::size_t i = 0; i < w.size(); ++i)
        {
            if (!w[i])
                continue;
            auto   d   = c.center - pts[i];
            double len = cv::norm(d);
            if (!len)
                continue;
            double    r = len - c.radius;
            cv::Vec3d jac{d.x / len, d.y / len, -1};
            h += w[i] * jac * jac.t();
            g += w[i] * r * jac;
            cost += w[i] * r * r;
        }
        for (int i = 0; i < 3; ++i) h(i, i) *= 1 + damping;
        auto delta = -(h.inv(cv::DECOMP_SVD) * g);
        if (cv::norm(delta) < 1e-10)
            break;
        Circle candidate{
            c.center + Point2d{delta[0], delta[1]},
              c.radius + delta[2]
        };
        double next = 0;
        for (std::size_t i = 0; i < w.size(); ++i)
        {
            double r = candidate.residual(pts[i]);
            next += w[i] * r * r;
        }
        if (candidate.radius > 0 && next < cost)
        {
            c = candidate;
            damping *= 0.2;
        }
        else
            damping *= 10;
    }
}
enum class Loss
{
    None,
    Huber,
    Tukey,
    Drop,
    Gauss
};

template<class Fit>
Weights robustWeights(Points pts, const Weights &sample, const Fit &fit, Loss loss, double factor)
{
    std::vector<double> abs;
    for (std::size_t i = 0; i < sample.size(); ++i)
        if (sample[i])
            abs.push_back(std::abs(fit.residual(pts[i])));
    auto middle = abs.begin() + abs.size() / 2;
    std::nth_element(abs.begin(), middle, abs.end());
    double  cutoff = factor * std::max(0.05, 1.4826 * (*middle));
    Weights w      = sample;
    for (std::size_t i = 0; i < w.size(); ++i)
        if (w[i])
        {
            double u = std::abs(fit.residual(pts[i])) / cutoff;
            switch (loss)
            {
            case Loss::Huber:
                w[i] = u > 1 ? 1 / u : 1;
                break;
            case Loss::Tukey:
                w[i] = u < 1 ? (1 - u * u) * (1 - u * u) : 0;
                break;
            case Loss::Drop:
                w[i] = u <= 1;
                break;
            case Loss::Gauss:
                w[i] = std::exp(-0.5 * u * u);
                break;
            default:
                break;
            }
        }
    return w;
}

template<int N, class Fit, class Minimal, class Refit>
std::optional<Fit> msac(Points pts, const Weights &sample, double tol, int limit, unsigned seed, Minimal minimal,
                        Refit refit)
{
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < sample.size(); ++i)
        if (sample[i])
            indices.push_back(i);
    if (indices.size() < N)
        return {};
    std::mt19937                               gen(seed);
    std::uniform_int_distribution<std::size_t> rnd(0, indices.size() - 1);
    std::optional<Fit>                         best;
    double                                     cost   = std::numeric_limits<double>::infinity();
    int                                        budget = limit > 0 ? limit : 2000;
    auto                                       score  = [&](const Fit &f, Weights &in)
    {
        double sum = 0;
        for (auto i : indices)
        {
            double r = f.residual(pts[i]);
            in[i]    = std::abs(r) <= tol;
            sum += std::min(tol * tol, r * r);
        }
        return sum;
    };
    Weights in(pts.size());
    for (int k = 0; k < budget; ++k)
    {
        std::array<Point2d, N>     set;
        std::array<std::size_t, N> ids{};
        for (int n = 0; n < N; ++n)
        {
            do
            {
                ids[n] = indices[rnd(gen)];
            }
            while (std::find(ids.begin(), ids.begin() + n, ids[n]) != ids.begin() + n);
            set[n] = pts[ids[n]];
        }
        auto f = minimal(set);
        if (!f)
            continue;
        double value = score(*f, in);
        if (value >= cost)
            continue;
        auto local = refit(in);
        if (local)
        {
            double val2 = score(*local, in);
            if (val2 <= value)
            {
                f     = local;
                value = val2;
            }
            else
                score(*f, in);
        }
        best           = f;
        cost           = value;
        double success = std::pow(std::accumulate(in.begin(), in.end(), 0.0) / indices.size(), N);
        if (success >= 1)
            break;
        if (success > 0)
        {
            double b = std::ceil(std::log(0.001) / std::log1p(-success));
            if (b < budget)
                budget = int(b);
        }
    }
    if (!best)
        return {};
    score(*best, in);
    return refit(in);
}

template<class Model, class Result>
void quality(Points pts, const Weights &selected, const Model &f, double tol, Result &r)
{
    double sum = 0;
    for (std::size_t i = 0; i < pts.size(); ++i)
    {
        if (!selected[i])
            continue;
        double d = std::abs(f.residual(pts[i]));
        if (d > tol)
            continue;
        r.inlier_indices.push_back(i);
        sum += d * d;
        r.max_residual = std::max(r.max_residual, d);
    }
    if (!r.inlier_indices.empty())
        r.rms = std::sqrt(sum / r.inlier_indices.size());
}
} // namespace

std::optional<LineFitResult> fitLine(Points pts, const LineFitParams &p)
{
    auto w = sampleWeights(pts.size(), p.max_num_points, p.clipping_end_points, 2);
    auto f = tls(pts, w);
    if (!f)
        return {};
    if (p.algorithm == LineFitAlgorithm::MsacLoRansac)
        f = msac<2, Line>(
            pts, w, p.distance_threshold, p.max_ransac_iterations, p.rand_seed,
            [](auto s) -> std::optional<Line>
            {
                auto d = s[1] - s[0];
                auto l = cv::norm(d);
                if (l == 0)
                    return {};
                Point2d n{-d.y / l, d.x / l};
                return Line{n, n.dot(s[0])};
            },
            [&](const auto &in) { return tls(pts, in); });
    else if (p.algorithm != LineFitAlgorithm::Regression)
    {
        const Loss losses[] = {Loss::None, Loss::Huber, Loss::Tukey, Loss::Drop, Loss::Gauss};
        for (int i = 0; i < p.iterations && f; ++i)
            f = tls(pts, robustWeights(pts, w, *f, losses[int(p.algorithm)], p.clipping_factor));
    }
    if (!f)
        return {};
    LineFitResult r;
    r.nx   = f->normal.x;
    r.ny   = f->normal.y;
    r.dist = f->dist;
    quality(pts, w, *f, p.distance_threshold, r);
    if (r.inlier_indices.size() < 2)
        return {};
    r.start = pts.front() - f->residual(pts.front()) * f->normal;
    r.end   = pts.back() - f->residual(pts.back()) * f->normal;
    return r;
}

double computeAngularCoverageDeg(std::span<const double> angles)
{
    if (angles.size() < 2)
        return 0;
    std::vector<double> a(angles.begin(), angles.end());
    for (auto &v : a)
    {
        v = std::fmod(v, 360.);
        if (v < 0)
            v += 360.;
    }
    std::sort(a.begin(), a.end());
    double gap = 360 + a.front() - a.back();
    for (std::size_t i = 1; i < a.size(); ++i) gap = std::max(gap, a[i] - a[i - 1]);
    return 360 - gap;
}

std::optional<CircleFitResult> fitCircle(Points pts, const CircleFitParams &p)
{
    auto                  w = sampleWeights(pts.size(), p.max_num_points, p.clipping_end_points, 3);
    std::optional<Circle> f;
    if (p.algorithm == CircleFitAlgorithm::MsacLoRansac)
        f = msac<3, Circle>(
            pts, w, p.distance_threshold, p.max_ransac_iterations, p.rand_seed,
            [](auto s) -> std::optional<Circle>
            {
                auto   u = s[1] - s[0], v = s[2] - s[0];
                double d = 2 * u.cross(v);
                if (std::abs(d) < 1e-12)
                    return {};
                Point2d off{(u.dot(u) * v.y - v.dot(v) * u.y) / d, (u.x * v.dot(v) - v.x * u.dot(u)) / d};
                return Circle{s[0] + off, cv::norm(off)};
            },
            [&](auto &in)
            {
                auto c = hyperCircle(pts, in);
                if (c)
                    geometric(pts, in, *c);
                return c;
            });
    else
    {
        f = hyperCircle(pts, w);
        if (!f)
            return {};
        bool geom = p.algorithm >= CircleFitAlgorithm::GeometricLM;
        Loss loss = Loss::None;
        if (p.algorithm == CircleFitAlgorithm::GeometricTukey || p.algorithm == CircleFitAlgorithm::AlgebraicTukey)
            loss = Loss::Tukey;
        if (p.algorithm == CircleFitAlgorithm::GeometricHuber || p.algorithm == CircleFitAlgorithm::AlgebraicHuber)
            loss = Loss::Huber;
        for (int i = 0; i < (loss == Loss::None ? 1 : p.iterations); ++i)
        {
            auto in = loss == Loss::None ? w : robustWeights(pts, w, *f, loss, p.clipping_factor);
            if (geom)
                geometric(pts, in, *f);
            else
            {
                f = hyperCircle(pts, in);
                if (!f)
                    return {};
            }
        }
    }
    if (!f)
        return {};
    CircleFitResult r;
    r.center = f->center;
    r.radius = f->radius;
    quality(pts, w, *f, p.distance_threshold, r);
    if (r.inlier_indices.size() < 3 || r.rms > p.max_rms)
        return {};
    std::vector<double> angles;
    double              winding = 0, prev = 0;
    for (auto i : r.inlier_indices)
    {
        auto   d     = pts[i] - f->center;
        double angle = std::atan2(d.y, d.x);
        if (!angles.empty())
            winding += std::remainder(angle - prev, 2 * std::numbers::pi);
        else
            r.start_phi_rad = angle;
        prev = angle;
        angles.push_back(angle * 180 / std::numbers::pi);
    }
    r.end_phi_rad = prev;
    r.clockwise   = winding >= 0;
    r.closed      = cv::norm(pts[r.inlier_indices.front()] - pts[r.inlier_indices.back()]) <= p.max_closure_dist;
    r.angular_coverage_deg = computeAngularCoverageDeg(angles);
    return r;
}
} // namespace irt::vision
