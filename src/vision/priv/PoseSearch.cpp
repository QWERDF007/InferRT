#include "PoseSearch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>

namespace irt::vision::matching {
Domain::Domain(const cv::Mat &image, const cv::Mat &m, cv::Point initial)
{
    require(!image.empty() && image.depth() == CV_8U, "Expected an 8-bit template");
    require(m.empty() || (m.type() == CV_8UC1 && m.size() == image.size()), "Invalid template mask");
    auto r = m.empty() ? cv::Rect({}, image.size()) : cv::boundingRect(m);
    require(!r.empty(), "Empty model domain");
    offset = r.tl() + initial;
    pixels = image(r).clone();
    if (m.empty())
        mask = cv::Mat(r.size(), CV_8U, cv::Scalar(255));
    else
        cv::compare(m(r), 0, mask, cv::CMP_GT);
    auto    mu = cv::moments(mask, true);
    Point2d local(mu.m10 / mu.m00, mu.m01 / mu.m00);
    origin = local + Point2d(offset);
    anchor = cv::Point(local);
    std::vector<cv::Point> pts;
    cv::findNonZero(mask, pts);
    auto b = cv::minAreaRect(pts);
    box    = {Point2d(b.center) - local, b.size.width + 1., b.size.height + 1., b.angle * CV_PI / 180.};
    for (const auto &p : pts) radius = std::max(radius, cv::norm(Point2d(p) - local));
}

int levelCount(cv::Size s, int requested)
{
    require(requested >= 0 && requested <= 10, "Invalid pyramid depth");
    int n = 1;
    for (int side = std::min(s.width, s.height); side >= 24 && n < (requested ? requested : 8); side = (side + 1) / 2)
        ++n;
    return n;
}

double angleStep(double r, double requested)
{
    return requested > 0 ? requested : std::clamp(1 / std::max(10., r), .2 * CV_PI / 180., 5 * CV_PI / 180.);
}

std::vector<cv::Mat> pyramid(cv::Mat image, int n)
{
    std::vector<cv::Mat> v{image};
    while (int(v.size()) < n)
    {
        cv::Mat next;
        cv::pyrDown(v.back(), next);
        v.push_back(next);
    }
    return v;
}

std::vector<Level> levels(const Domain &d, int n)
{
    auto               imgs = pyramid(d.pixels, n);
    std::vector<Level> v;
    cv::Mat            mask = d.mask;
    for (int l = 0; l < n; ++l)
    {
        if (l)
        {
            cv::Mat next;
            cv::resize(mask, next, imgs[l].size(), 0, 0, cv::INTER_AREA);
            cv::compare(next, 128, mask, cv::CMP_GE);
        }
        v.push_back({imgs[l], mask.clone(), cv::Point(Point2d(d.anchor) * (1. / (1 << l)))});
    }
    return v;
}

float sample(const cv::Mat &a, Point2d p)
{
    int x = cvFloor(p.x), y = cvFloor(p.y);
    if (x < 0 || y < 0 || x + 1 >= a.cols || y + 1 >= a.rows)
        return 0;
    float dx = float(p.x - x), dy = float(p.y - y);
    auto  row = a.ptr<float>(y) + x, next = a.ptr<float>(y + 1) + x;
    return (1 - dy) * (row[0] + (row[1] - row[0]) * dx) + dy * (next[0] + (next[1] - next[0]) * dx);
}

Transform2D transform(Point2d ref, Point2d cur, double a, double s)
{
    auto t  = Transform2D::fromSimilarity(s, a, 0, 0);
    auto tr = cur - t.apply(ref);
    t.m[2]  = tr.x;
    t.m[5]  = tr.y;
    return t;
}

cv::FileStorage writer(const char *kind, const Domain &d)
{
    cv::FileStorage f("model.yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::BASE64);
    f << "kind" << kind << "offset" << d.offset << "anchor" << d.anchor << "origin" << d.origin << "box_center"
      << d.box.center << "box_width" << d.box.width << "box_height" << d.box.height << "box_angle" << d.box.angle_rad;
    return f;
}

Domain readDomain(const cv::FileStorage &f)
{
    Domain d;
    f["offset"] >> d.offset;
    f["anchor"] >> d.anchor;
    f["origin"] >> d.origin;
    f["box_center"] >> d.box.center;
    d.box.width     = double(f["box_width"]);
    d.box.height    = double(f["box_height"]);
    d.box.angle_rad = double(f["box_angle"]);
    return d;
}

cv::FileStorage reader(std::span<const std::uint8_t> bytes, const char *kind)
{
    cv::FileStorage f(std::string(bytes.begin(), bytes.end()), cv::FileStorage::READ | cv::FileStorage::MEMORY);
    require(f.isOpened() && std::string(f["kind"]) == kind, "Unsupported matching model");
    return f;
}

namespace {
std::vector<double> grid(Range r, double origin)
{
    std::vector<double> v{r.lo};
    if (r.hi > r.lo)
    {
        for (double i = std::floor((r.lo - origin) / r.step) + 1; origin + i * r.step < r.hi - 1e-10; ++i)
        {
            auto p = origin + i * r.step;
            if (p > r.lo + 1e-10)
                v.push_back(p);
        }
        v.push_back(r.hi);
    }
    return v;
}

cv::RotatedRect bounds(const Domain &d, const Pose &p)
{
    auto offset = d.box.center + d.origin - Point2d(d.offset + d.anchor);
    auto c      = transform({}, p.center, p.angle, p.scale).apply(offset);
    return {cv::Point2f(c), cv::Size2f(float(d.box.width * p.scale), float(d.box.height * p.scale)),
            float((p.angle + d.box.angle_rad) * 180. / CV_PI)};
}

void suppress(std::vector<Pose> &poses, const Domain &domain, const Search &s, int limit)
{
    std::stable_sort(poses.begin(), poses.end(), [](const Pose &a, const Pose &b) { return a.score > b.score; });
    std::vector<cv::RotatedRect> kept;
    std::vector<Pose>            out;
    for (auto &p : poses)
    {
        auto b         = bounds(domain, p);
        if (s.exclude)
        {
            const auto &r = *s.exclude;
            const cv::RotatedRect source({r.x + (r.width - 1) * .5f, r.y + (r.height - 1) * .5f},
                                         cv::Size2f(r.size()), 0);
            std::vector<cv::Point2f> intersection;
            cv::rotatedRectangleIntersection(source, b, intersection);
            double area = intersection.size() < 3 ? 0 : cv::contourArea(intersection);
            if (3 * area >= source.size.area() + b.size.area())
                continue;
        }
        bool duplicate = false;
        for (auto &a : kept)
        {
            if ((a.boundingRect() & b.boundingRect()).empty())
                continue;
            std::vector<cv::Point2f> overlap;
            cv::rotatedRectangleIntersection(a, b, overlap);
            if (overlap.size() < 3)
                continue;
            double area = cv::contourArea(overlap), den = s.metric == OverlapMetric::MinArea
                                                            ? std::min(a.size.area(), b.size.area())
                                                            : a.size.area() + b.size.area() - area;
            if (area / den > s.overlap)
            {
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
        {
            kept.push_back(b);
            out.push_back(p);
            if (limit && int(out.size()) >= limit)
                break;
        }
    }
    poses = std::move(out);
}
} // namespace

void quadraticPeak(Pose &p, Range angles, Range scales,
                   const std::function<cv::Mat(double, double, cv::Rect)> &response)
{
    cv::Point c(p.center);
    if (c.x < 1 || c.y < 1)
        return;
    cv::Rect         roi(c.x - 1, c.y - 1, 3, 3);
    std::vector<int> axes{0, 1};
    if (p.angle - angles.step >= angles.lo && p.angle + angles.step <= angles.hi)
        axes.push_back(2);
    if (p.scale - scales.step >= scales.lo && p.scale + scales.step <= scales.hi)
        axes.push_back(3);
    std::map<std::pair<int, int>, cv::Mat> grids;
    auto                                   value = [&](cv::Vec4i index)
    {
        auto key         = std::pair(index[2], index[3]);
        auto [it, fresh] = grids.try_emplace(key);
        if (fresh)
            it->second = response(p.angle + index[2] * angles.step, p.scale + index[3] * scales.step, roi);
        return double(it->second.at<float>(index[1] + 1, index[0] + 1));
    };
    int       n = int(axes.size());
    cv::Mat   h(n, n, CV_64F), g(n, 1, CV_64F);
    cv::Vec4i zero  = cv::Vec4i::all(0);
    double    score = value(zero);
    for (int i = 0; i < n; i++)
    {
        auto u     = zero;
        u[axes[i]] = 1;
        double hi = value(u), lo = value(-u);
        if (hi < -1 || lo < -1)
            return;
        g.at<double>(i)    = .5 * (hi - lo);
        h.at<double>(i, i) = hi + lo - 2 * score;
        for (int j = 0; j < i; j++)
        {
            auto v             = zero;
            v[axes[j]]         = 1;
            h.at<double>(i, j) = h.at<double>(j, i)
                = .25 * (value(u + v) - value(u - v) - value(-u + v) + value(-u - v));
        }
    }
    cv::Mat delta;
    if (!cv::solve(-h, g, delta, cv::DECOMP_CHOLESKY) || cv::norm(delta, cv::NORM_INF) > 1)
        return;
    p.center += Point2d(delta.at<double>(0), delta.at<double>(1));
    for (int i = 2; i < n; i++)
    {
        if (axes[i] == 2)
            p.angle += delta.at<double>(i) * angles.step;
        else
            p.scale += delta.at<double>(i) * scales.step;
    }
    p.score = std::min(1., score + .5 * g.dot(delta));
}

std::vector<Pose> search(const Domain &d, const Search &s, cv::Size size, const cv::Mat &mask, const Response &response,
                         const Refine &refine)
{
    require(!size.empty() && (mask.empty() || (mask.type() == CV_8UC1 && mask.size() == size)),
            "Invalid search image or mask");
    if (s.exclude)
    {
        const auto &r = *s.exclude;
        require(!r.empty() && r.x >= 0 && r.y >= 0 && r.x <= size.width - r.width
                    && r.y <= size.height - r.height, "Invalid exclusion ROI");
    }
    require(s.count >= 0 && std::isfinite(s.threshold) && s.overlap >= 0 && s.overlap <= 1 && s.bottom <= s.top, "Invalid matching parameters");
    if (s.angle.lo > s.angle.hi || s.scale.lo > s.scale.hi)
        return {};
    auto until   = std::chrono::steady_clock::now() + std::chrono::milliseconds(s.timeout);
    auto expired = [&]
    {
        return s.timeout > 0 && std::chrono::steady_clock::now() >= until;
    };
    cv::Rect allowed = mask.empty() ? cv::Rect({}, size) : cv::boundingRect(mask);
    if (allowed.empty())
        return {};
    auto visible_in = [&](const Pose &p, const cv::Mat &m)
    {
        auto ref = d.origin - Point2d(d.offset + d.anchor);
        auto c   = cv::Point(transform({}, p.center, p.angle, p.scale).apply(ref));
        return allowed.contains(c) && (m.empty() || m.at<uchar>(c));
    };
    auto visible = [&](const Pose &p) { return visible_in(p, mask); };
    int                            top = s.top, factor = 1 << top;
    cv::Mat                        coarse_mask;
    if (!mask.empty() && top > 0)
    {
        const double ref_len = cv::norm(d.origin - Point2d(d.offset + d.anchor));
        const int    margin  = std::max(
            1, int(std::ceil(3.0 * factor + 2.0 + ref_len * 0.5 * factor * (s.angle.step + s.scale.step))));
        if (2 * margin + 1 < std::max(size.width, size.height))
        {
            const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {2 * margin + 1, 2 * margin + 1});
            cv::dilate(mask, coarse_mask, kernel, {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        }
    }
    auto                           angles = grid({s.angle.lo, s.angle.hi, s.angle.step * factor}, 0),
                                   scales = grid({s.scale.lo, s.scale.hi, s.scale.step * factor}, 1);
    std::vector<std::vector<Pose>> jobs(angles.size() * scales.size());
    const cv::Mat                  collect_mask = (top > 0 && !coarse_mask.empty()) ? coarse_mask : (top == 0 ? mask : cv::Mat());
    auto                           collect = [&](const cv::Range &range)
    {
        for (int j = range.start; j < range.end && !expired(); ++j)
        {
            double   a = angles[j / scales.size()], k = scales[j % scales.size()];
            cv::Rect r(allowed.x / factor - 2, allowed.y / factor - 2, (allowed.width + factor - 1) / factor + 4,
                       (allowed.height + factor - 1) / factor + 4);
            r &= cv::Rect(0, 0, (size.width + factor - 1) / factor, (size.height + factor - 1) / factor);
            auto    scores = response(top, a, k, r);
            cv::Mat peaks;
            cv::dilate(scores, peaks, {});
            for (int y = 0; y < scores.rows; ++y)
                for (int x = 0; x < scores.cols; ++x)
                {
                    float v = scores.at<float>(y, x);
                    if (v < std::max(-1., s.threshold - (top ? .28 : .025)) || v != peaks.at<float>(y, x))
                        continue;
                    Pose p{Point2d(x + r.x, y + r.y) * factor, a, k, v};
                    if (!collect_mask.empty() && !visible_in(p, collect_mask))
                        continue;
                    jobs[j].push_back(p);
                }
        }
    };
    if (s.parallelism == 1)
        collect({0, int(jobs.size())});
    else
        cv::parallel_for_({0, int(jobs.size())}, collect, s.parallelism > 0 ? s.parallelism : -1);
    std::vector<Pose> poses;
    for (auto &job : jobs) poses.insert(poses.end(), job.begin(), job.end());
    suppress(poses, d, s, s.count ? int(std::clamp<int64_t>(8LL * s.count, 12, INT_MAX)) : 0);
    for (int l = top - 1; l >= s.bottom && !expired(); --l)
    {
        int f = 1 << l;
        for (auto &p : poses)
        {
            Pose best  = p;
            best.score = -2;
            cv::Point at(p.center * (1. / f));
            auto      area = cv::Rect(at.x - 3, at.y - 3, 7, 7)
                           & cv::Rect(0, 0, (size.width + f - 1) / f, (size.height + f - 1) / f);
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j)
                {
                    double a = p.angle + i * s.angle.step * f, k = p.scale + j * s.scale.step * f;
                    if (a < s.angle.lo - 1e-9 || a > s.angle.hi + 1e-9 || k < s.scale.lo - 1e-9
                        || k > s.scale.hi + 1e-9)
                        continue;
                    auto      values = response(l, a, k, area);
                    double    v;
                    cv::Point q;
                    cv::minMaxLoc(values, nullptr, &v, nullptr, &q);
                    if (v > best.score)
                        best = {Point2d(q + area.tl()) * f, a, k, v};
                }
            if (best.score >= s.threshold - .28 || !s.tolerant)
                p = best;
        }
    }
    if (expired())
        throw Exception(Status::NOT_READY, "Template search timed out");
    for (auto &p : poses)
    {
        if (expired())
            throw Exception(Status::NOT_READY, "Template search timed out");
        refine(p, s.bottom);
    }
    poses.erase(
        std::remove_if(poses.begin(), poses.end(), [&](auto &p) { return p.score < s.threshold || !visible(p); }),
        poses.end());
    suppress(poses, d, s, s.count);
    if (expired())
        throw Exception(Status::NOT_READY, "Template search timed out");
    return poses;
}
} // namespace irt::vision::matching
