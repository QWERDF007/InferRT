#pragma once

#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/Vision.hpp>

#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <variant>
#include <map>
#include <type_traits>

namespace irt {

struct MatchOptions
{
    double                  min_score{0.5};
    int                     top_k{0}; // zero returns all qualifying matches
    std::optional<cv::Rect> exclude{};
    double                  max_overlap{0.5};
    int                     timeout_ms{0};
};

struct Match
{
    cv::Point2d         center;
    double              angle; // radians, clockwise
    double              scale;
    double              score;
    vision::Transform2D transform; // template-local pixel centers -> search image
};

struct LearnOptions
{
    double angle_extent_rad{2 * std::numbers::pi}; // centered on zero
    int    num_levels{0};
};

template<class Model, class CreateParams, class FindParams>
class TemplateMatcher
{
public:
    static TemplateMatcher learn(const cv::Mat &image, std::optional<cv::Rect> roi = {},
                                 LearnOptions options = {}, const cv::Mat &mask = {})
    {
        const auto area = roi.value_or(cv::Rect({}, image.size()));
        if (area.empty() || area.x < 0 || area.y < 0 || area.x > image.cols - area.width
            || area.y > image.rows - area.height)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Training ROI outside image");
        if (!(options.angle_extent_rad >= 0 && options.angle_extent_rad <= 2 * std::numbers::pi))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid angle extent");
        CreateParams p;
        p.angle_start_rad  = -0.5 * options.angle_extent_rad;
        p.angle_extent_rad = options.angle_extent_rad;
        p.num_levels       = options.num_levels;
        return TemplateMatcher(Model::create(image(area), mask, p));
    }

    std::vector<Match> find(const cv::Mat &image, MatchOptions options = {}, const cv::Mat &mask = {}) const
    {
        return prepare(image).find(options, mask);
    }

    class Prepared
    {
    public:
        std::vector<Match> find(MatchOptions options = {}, const cv::Mat &mask = {}) const
        {
            if (!scene_)
                throw Exception(Status::INVALID_OPERATION, "Empty prepared search");
            return matches(model_.findScene(*scene_, params(options), mask));
        }

    private:
        friend class TemplateMatcher;
        Prepared(const Model &model, const cv::Mat &image) : model_(model), scene_(model.prepareScene(image)) {}

        Model model_;
        std::shared_ptr<const typename Model::Scene> scene_;
    };

    // Owns the template and derived search data. The input pixels may be reused on return.
    Prepared prepare(const cv::Mat &image) const { return Prepared(model_, image); }

    std::vector<std::uint8_t> serialize() const { return model_.serialize(); }
    static TemplateMatcher deserialize(std::span<const std::uint8_t> bytes)
    {
        return TemplateMatcher(Model::deserialize(bytes));
    }

private:
    static FindParams params(MatchOptions options)
    {
        FindParams p;
        p.min_score   = options.min_score;
        p.num_matches = options.top_k;
        p.exclude     = options.exclude;
        p.max_overlap = options.max_overlap;
        p.timeout_ms = options.timeout_ms;
        return p;
    }

    static std::vector<Match> matches(const auto &hits)
    {
        std::vector<Match> result;
        result.reserve(hits.size());
        for (const auto &hit : hits)
        {
            if constexpr (std::is_same_v<Model, vision::ShapeModel>)
                result.push_back({hit.center, hit.angle_rad, hit.scale, hit.score, hit.similarity_transform});
            else
                result.push_back({hit.center, hit.angle_rad, 1., hit.score, hit.alignment});
        }
        return result;
    }

    explicit TemplateMatcher(Model model) : model_(std::move(model)) {}
    Model model_;
};

using ShapeMatcher = TemplateMatcher<vision::ShapeModel, vision::ShapeModelCreateParams, vision::ShapeModelFindParams>;
using NccMatcher   = TemplateMatcher<vision::NccModel, vision::NccModelCreateParams, vision::NccModelFindParams>;

struct CircleMeasurement
{
    std::optional<vision::MetrologyCircleResult> value;
    std::string reason;
    std::size_t sample_count{}, observable_count{}, inlier_count{};
    std::size_t out_of_bounds_count{}, low_contrast_count{}, subpixel_failed_count{};
    std::vector<cv::Point2d> candidates;
    std::vector<vision::MeasureRectangle2> geometry;

    bool valid() const noexcept { return value.has_value(); }
};

class INFERRT_VISION_API CircleGauge
{
public:
    CircleGauge(cv::Point2d center, double radius, vision::MetrologyObjectParams options = {},
                double start_angle = 0, double end_angle = 2 * std::numbers::pi,
                std::optional<std::pair<double, double>> search_radius = {});
    CircleMeasurement measure(const cv::Mat &image, const vision::Transform2D &pose = {}, bool diagnostics = false) const;
    CircleMeasurement measure(const cv::Mat &image, const Match *pose) const
    {
        return measure(image, pose ? pose->transform : vision::Transform2D{});
    }
    cv::Point2d center() const { return center_; }
    double radius() const { return radius_; }
    double startAngle() const { return start_; }
    double endAngle() const { return end_; }
    const vision::MetrologyObjectParams &options() const { return options_; }
    auto searchRadius() const { return search_; }

private:
    cv::Point2d center_;
    double radius_, start_, end_;
    vision::MetrologyObjectParams options_;
    std::optional<std::pair<double, double>> search_;
};

struct LinearMeasurement
{
    std::optional<double> value; // Signed offset for a line, absolute distance or median width otherwise.
    std::string reason;
    std::size_t sample_count{}, inlier_count{};
    std::size_t out_of_bounds_count{}, low_contrast_count{}, subpixel_failed_count{};
    std::vector<cv::Point2d> edges;
    std::optional<vision::MetrologyLineResult> line;
    bool valid() const noexcept { return value.has_value(); }
};

class INFERRT_VISION_API LineGauge
{
public:
    LineGauge(cv::Point2d start, cv::Point2d end, vision::MetrologyObjectParams options = {});
    LinearMeasurement measure(const cv::Mat &image, const vision::Transform2D &pose = {}) const;
    cv::Point2d start() const { return start_; }
    cv::Point2d end() const { return end_; }
    const auto &options() const { return options_; }

private:
    cv::Point2d start_, end_;
    vision::MetrologyObjectParams options_;
};

struct INFERRT_VISION_API WidthGauge
{
    explicit WidthGauge(LineGauge axis, bool bright = true) : axis(std::move(axis)), bright(bright) {}
    LinearMeasurement measure(const cv::Mat &image, const vision::Transform2D &pose = {}) const;
    LineGauge axis;
    bool bright;
};

struct INFERRT_VISION_API DistanceGauge
{
    LineGauge first, second;
    LinearMeasurement measure(const cv::Mat &image, const vision::Transform2D &pose = {}) const;
};

enum class Decision { Accept, Reject, Review };
using Locator = std::variant<std::monostate, ShapeMatcher, NccMatcher>;
using Gauge = std::variant<CircleGauge, LineGauge, WidthGauge, DistanceGauge>;
using Reading = std::variant<CircleMeasurement, LinearMeasurement>;

struct InspectionResult
{
    Decision decision{Decision::Review};
    std::optional<Match> pose;
    std::vector<std::string> reasons;
    std::map<std::string, Reading> measurements;
    const Reading &operator[](const std::string &name) const { return measurements.at(name); }
};

class INFERRT_VISION_API Inspection
{
public:
    explicit Inspection(Locator locator = {}, double min_score = .5);
    void add(std::string name, Gauge gauge, std::pair<double, double> limits_px);
    InspectionResult run(const cv::Mat &image, bool diagnostics = false, int timeout_ms = 0) const;
    std::vector<InspectionResult> runEach(const cv::Mat &image, bool diagnostics = false) const;
    std::string explain() const;

private:
    struct Check
    {
        std::string name;
        Gauge gauge;
        std::pair<double, double> limits;
    };
    std::vector<InspectionResult> inspect(const cv::Mat &image, bool diagnostics, bool each, int timeout_ms) const;
    Locator locator_;
    double min_score_;
    std::vector<Check> checks_;
};
} // namespace irt
