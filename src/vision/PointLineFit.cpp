#include <inferrt/vision/GeometryFit.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace irt::vision {
Transform2D vectorAngleToRigid(Point2d ref, double a, Point2d cur, double b) noexcept
{
    auto t = Transform2D::fromRigid(b - a, 0, 0);
    auto d = cur - t.apply(ref);
    t.m[2] = d.x;
    t.m[5] = d.y;
    return t;
}

namespace {
struct Observation
{
    Point2d p, q, n;
    double  weight;
};

using Rows = std::vector<Observation>;

std::optional<PointLineFitResult> solve(std::span<const PointLineCorrespondence> input, const PointLineFitOptions &o,
                                        std::optional<double> hint)
{
    if (input.empty())
        return {};
    Rows    rows;
    Point2d pivot{};
    double  total = 0;
    for (auto &c : input)
    {
        if (!std::isfinite(c.point.x) || !std::isfinite(c.point.y) || !std::isfinite(c.line_p1.x)
            || !std::isfinite(c.line_p1.y) || !std::isfinite(c.line_p2.x) || !std::isfinite(c.line_p2.y)
            || !std::isfinite(c.weight))
            return {};
        auto   v   = c.line_p2 - c.line_p1;
        double len = cv::norm(v);
        if (!(len > 0 && c.weight > 0))
            return {};
        rows.push_back({
            c.point,
            (c.line_p1 + c.line_p2) * 0.5,
            {-v.y / len, v.x / len},
            c.weight
        });
        pivot += c.weight * c.point;
        total += c.weight;
    }
    pivot /= total;
    PointLineFitResult out;
    for (int round = 0; round < (o.robust ? 6 : 1); ++round)
    {
        cv::Matx22d h = cv::Matx22d::zeros();
        for (auto &r : rows)
        {
            cv::Vec2d n{r.n.x, r.n.y};
            h += r.weight * (n * n.t());
        }
        cv::Matx22d axes;
        cv::Vec2d   eig;
        cv::eigen(h, eig, axes);
        out.effective_rank = eig[1] > o.min_angle_sine * o.min_angle_sine * eig[0] ? 2 : 1;
        out.condition_number
            = out.effective_rank == 2 ? std::sqrt(eig[0] / eig[1]) : std::numeric_limits<double>::infinity();
        cv::Matx22d inv   = axes.t() * cv::Matx22d(1 / eig[0], 0, 0, out.effective_rank == 2 ? 1 / eig[1] : 0) * axes;
        auto        rigid = [&](double a)
        {
            auto      t = vectorAngleToRigid(pivot, 0, pivot, a);
            cv::Vec2d rhs{0, 0};
            for (auto &r : rows)
            {
                double e = r.n.dot(r.q - t.apply(r.p));
                rhs += r.weight * e * cv::Vec2d(r.n.x, r.n.y);
            }
            auto d = inv * rhs;
            t.m[2] += d[0];
            t.m[5] += d[1];
            return t;
        };
        auto cost = [&](const Transform2D &t)
        {
            double sum = 0;
            for (auto &r : rows)
            {
                double e = r.n.dot(t.apply(r.p) - r.q);
                sum += r.weight * e * e;
            }
            return sum;
        };
        if (o.type == TransformFitType::Translation)
            out.transform = rigid(0);
        else if (o.type == TransformFitType::Rigid)
        {
            constexpr double step = 2 * std::numbers::pi / 72;
            double           best = std::numeric_limits<double>::infinity(), tie = best;
            double           initial  = hint.value_or(0.);
            auto             consider = [&](double a)
            {
                auto   t = rigid(a);
                double c = cost(t), d = 0;
                if (hint)
                    d = std::abs(std::remainder(a - *hint, 2 * std::numbers::pi));
                else
                    for (auto &r : rows) d += r.weight * cv::norm(t.apply(r.p) - r.q);
                if (c < best - 1e-16 || (std::abs(c - best) <= 1e-16 && d < tie))
                {
                    best          = c;
                    tie           = d;
                    out.transform = t;
                }
            };
            consider(initial);
            // Directed segment pairs fix the orientation hemisphere; point-only fits have no such constraint.
            const int halfRange = hint ? 18 : 36;
            for (int j = -halfRange; j < halfRange; ++j)
            {
                double a = initial + j * step, c = cost(rigid(a));
                if (c > cost(rigid(a - step)) || c > cost(rigid(a + step)))
                    continue;
                double lo = a - step, hi = a + step;
                for (int it = 0; it < 54; ++it)
                {
                    double l = (2 * lo + hi) / 3, r = (lo + 2 * hi) / 3;
                    if (cost(rigid(l)) < cost(rigid(r)))
                        hi = r;
                    else
                        lo = l;
                }
                consider((lo + hi) / 2);
            }
        }
        else
        {
            const bool sim  = o.type == TransformFitType::Similarity;
            int        cols = sim ? 4 : 6;
            if (rows.size() < std::size_t(cols))
                return {};
            cv::Mat A(int(rows.size()), cols, CV_64F), b(int(rows.size()), 1, CV_64F), x;
            for (int i = 0; i < A.rows; ++i)
            {
                const auto &r   = rows[i];
                auto        p   = r.p - pivot;
                double      w   = std::sqrt(r.weight);
                auto        row = A.ptr<double>(i);
                if (sim)
                {
                    row[0] = w * r.n.dot(p);
                    row[1] = w * r.n.dot({-p.y, p.x});
                    row[2] = w * r.n.x;
                    row[3] = w * r.n.y;
                }
                else
                {
                    row[0] = w * r.n.x * p.x;
                    row[1] = w * r.n.x * p.y;
                    row[2] = w * r.n.x;
                    row[3] = w * r.n.y * p.x;
                    row[4] = w * r.n.y * p.y;
                    row[5] = w * r.n.y;
                }
                b.at<double>(i) = w * r.n.dot(r.q - pivot);
            }
            cv::Mat w_svd, u_svd, vt_svd;
            cv::SVD::compute(A, w_svd, u_svd, vt_svd);
            const double s_max = w_svd.at<double>(0);
            const double s_min = w_svd.at<double>(cols - 1);
            if (!(s_max > 0 && std::isfinite(s_max) && std::isfinite(s_min)
                  && s_min > o.min_angle_sine * s_max))
                return {};
            out.condition_number = std::max(out.condition_number, s_max / s_min);
            if (!cv::solve(A, b, x, cv::DECOMP_SVD))
                return {};
            auto  v = x.ptr<double>();
            auto &t = out.transform;
            if (sim)
                t.m = {v[0], -v[1], v[2], v[1], v[0], v[3]};
            else
                std::copy_n(v, 6, t.m.begin());
            auto displacement = pivot - t.apply(pivot);
            t.m[2] += displacement.x + v[2];
            t.m[5] += displacement.y + (sim ? v[3] : v[5]);
            if (!t.isFinite())
                return {};
            const double det = t.determinant();
            if (sim ? !(det > 1e-12) : !(std::abs(det) > 1e-12))
                return {};
        }
        if (!out.transform.isFinite())
            return {};
        if ((o.type == TransformFitType::Translation || o.type == TransformFitType::Rigid)
            && !(out.transform.determinant() > 0))
            return {};
        double sum       = 0;
        out.max_residual = 0;
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            auto  &r = rows[i];
            double e = std::abs(r.n.dot(out.transform.apply(r.p) - r.q));
            sum += input[i].weight * e * e;
            out.max_residual = std::max(out.max_residual, e);
            if (o.robust)
                r.weight = input[i].weight * (e <= o.huber_delta ? 1 : o.huber_delta / e);
        }
        out.rms_residual = std::sqrt(sum / total);
    }
    if (!std::isfinite(out.rms_residual) || !std::isfinite(out.max_residual))
        return {};
    if (o.max_rms_residual >= 0 && out.rms_residual > o.max_rms_residual)
        return {};
    return out;
}
} // namespace

std::optional<PointLineFitResult> pointLineToTransform2D(std::span<const PointLineCorrespondence> c,
                                                         const PointLineFitOptions               &o)
{
    return solve(c, o, {});
}

std::optional<PointLineFitResult> segmentsToRigidTransform2D(std::span<const Segment2d> a, std::span<const Segment2d> b,
                                                             const PointLineFitOptions &o)
{
    if (a.size() != b.size())
        return {};
    std::vector<PointLineCorrespondence> rows;
    double                               x = 0, y = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (!a[i].length() || !b[i].length())
            return {};
        auto u = a[i].unitDirection(), v = b[i].unitDirection();
        x += u.dot(v);
        y += u.cross(v);
        rows.push_back({a[i].start, b[i].start, b[i].end});
        rows.push_back({a[i].end, b[i].start, b[i].end});
    }
    return solve(rows, o, std::atan2(y, x));
}
} // namespace irt::vision
