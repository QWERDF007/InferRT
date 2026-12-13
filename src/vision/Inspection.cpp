#include <inferrt/vision.hpp>
#include "priv/MeasurementFrame.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <locale>
#include <sstream>

namespace irt {
Inspection::Inspection(Locator locator, double min_score) : locator_(std::move(locator)), min_score_(min_score)
{
    if (!(min_score >= 0 && min_score <= 1))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected min_score in [0,1]");
}

void Inspection::add(std::string name, Gauge gauge, std::pair<double, double> limits)
{
    if (name.empty() || std::any_of(checks_.begin(), checks_.end(), [&](const auto &c) { return c.name == name; }))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a unique, nonempty measurement name");
    if (!std::isfinite(limits.first) || !std::isfinite(limits.second) || limits.first > limits.second)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected ordered finite limits");
    checks_.push_back({std::move(name), std::move(gauge), limits});
}

std::string Inspection::explain() const
{
    if (checks_.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Inspection requires at least one measurement");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const auto describe = [&](const vision::MetrologyObjectParams &options, const char *prefix = "") {
        using Mode = vision::ColorChannelMode;
        const char *channel = "unknown";
        switch (options.channel_mode)
        {
        case Mode::LuminanceGray: channel = "gray"; break;
        case Mode::Channel0: channel = "channel0"; break;
        case Mode::ChannelRed: channel = "red"; break;
        }
        out << ' ' << prefix << "channel=" << channel << ' ' << prefix << "threshold=" << options.measure_threshold;
        if (options.num_measures > 0)
            out << ' ' << prefix << "count=" << options.num_measures;
        else
            out << ' ' << prefix << "spacing=" << options.measure_distance << " px";
    };
    out << "CPU / " << (locator_.index() == 0 ? "image coordinates" :
                        locator_.index() == 1 ? "ShapeMatcher" : "NccMatcher");
    if (locator_.index()) out << " min_score=" << min_score_;
    for (const auto &check : checks_)
    {
        static constexpr const char *names[]{"CircleGauge", "LineGauge", "WidthGauge", "DistanceGauge"};
        out << '\n' << check.name << " / " << names[check.gauge.index()] << " / ["
            << check.limits.first << ", " << check.limits.second << "] px";
        if (auto circle = std::get_if<CircleGauge>(&check.gauge))
        {
            if (auto bounds = circle->searchRadius())
                out << " search=[" << bounds->first << ", " << bounds->second << "] px";
            describe(circle->options());
        }
        else if (auto line = std::get_if<LineGauge>(&check.gauge))
            describe(line->options());
        else if (auto width = std::get_if<WidthGauge>(&check.gauge))
        {
            out << (width->bright ? " bright" : " dark");
            describe(width->axis.options());
        }
        else
        {
            const auto &distance = std::get<DistanceGauge>(check.gauge);
            describe(distance.first.options(), "first.");
            describe(distance.second.options(), "second.");
        }
    }
    return out.str();
}

std::vector<InspectionResult> Inspection::inspect(const cv::Mat &image, bool diagnostics, bool each, int timeout_ms) const
{
    if (timeout_ms < 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a nonnegative timeout");
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    const auto expired = [&] { return timeout_ms && Clock::now() >= deadline; };
    if (checks_.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Inspection requires at least one measurement");
    std::vector<Match> hits;
    if (locator_.index())
    {
        const MatchOptions options{.min_score = min_score_, .top_k = each ? 0 : 2, .timeout_ms = timeout_ms};
        try
        {
            hits = std::visit([&](const auto &locator) -> std::vector<Match> {
                if constexpr (std::is_same_v<std::decay_t<decltype(locator)>, std::monostate>) return {};
                else return locator.find(image, options);
            }, locator_);
        }
        catch (const Exception &e)
        {
            if (!timeout_ms || e.code() != Status::NOT_READY) throw;
            return {InspectionResult{.reasons = {"timeout"}}};
        }
        if (expired())
            return {InspectionResult{.reasons = {"timeout"}}};
        if (!each && hits.size() != 1)
        {
            InspectionResult result;
            result.reasons.emplace_back(hits.empty() ? "no_match" : "ambiguous_pose");
            return {std::move(result)};
        }
    }
    std::vector<InspectionResult> results(locator_.index() ? hits.size() : 1);
    vision::MeasurementFrame frame(image);
    for (std::size_t i = 0; i < results.size(); ++i)
    {
        auto &result = results[i];
        if (!hits.empty()) result.pose = hits[i];
        const auto pose = result.pose ? result.pose->transform : vision::Transform2D{};
        result.decision = Decision::Accept;
        for (const auto &check : checks_)
        {
            auto evaluate = [&](const auto &gauge) -> Reading {
                using G = std::decay_t<decltype(gauge)>;
                auto reading = [&] {
                    if constexpr (std::is_same_v<G, CircleGauge>)
                        return gauge.measure(frame.channel(gauge.options().channel_mode), pose, diagnostics);
                    else if constexpr (std::is_same_v<G, WidthGauge>)
                        return gauge.measure(frame.channel(gauge.axis.options().channel_mode), pose);
                    else if constexpr (std::is_same_v<G, DistanceGauge>)
                        return frame.distance(gauge, pose);
                    else
                        return gauge.measure(frame.channel(gauge.options().channel_mode), pose);
                }();
                if (!reading.valid())
                {
                    result.reasons.push_back(check.name + ":" + reading.reason);
                    result.decision = Decision::Review;
                    return reading;
                }
                const double value = [&] {
                    if constexpr (std::is_same_v<G, CircleGauge>) return reading.value->circle.radius;
                    else return *reading.value;
                }();
                if (!std::isfinite(value))
                {
                    result.reasons.push_back(check.name + ":nonfinite");
                    result.decision = Decision::Review;
                }
                else if (value < check.limits.first || value > check.limits.second)
                {
                    result.reasons.push_back(check.name + ":outside_limits");
                    if (result.decision != Decision::Review) result.decision = Decision::Reject;
                }
                return reading;
            };
            result.measurements.emplace(check.name, std::visit(evaluate, check.gauge));
            if (expired())
            {
                result.decision = Decision::Review;
                result.reasons.emplace_back("timeout");
                break;
            }
        }
    }
    return results;
}

InspectionResult Inspection::run(const cv::Mat &image, bool diagnostics, int timeout_ms) const
{
    auto results = inspect(image, diagnostics, false, timeout_ms);
    return std::move(results.front());
}

std::vector<InspectionResult> Inspection::runEach(const cv::Mat &image, bool diagnostics) const
{
    return inspect(image, diagnostics, true, 0);
}
} // namespace irt
