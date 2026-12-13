#pragma once

#include <inferrt/vision/ShapeModel.hpp> // OverlapMetric
#include <inferrt/vision/VisionTypes.hpp>

#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

namespace irt::vision {

enum class NccMetric : std::uint8_t
{
    UsePolarity          = 0,
    IgnoreGlobalPolarity = 1 // |ZNCC|
};

enum class NccSubPixel : std::uint8_t
{
    None                   = 0,
    QuadraticInterpolation = 1, // 3D quadratic fit on (x, y, theta) score grid (requires >= 2px border margin)
    InverseCompositionalGN = 2  // Continuous IC-GN intensity alignment refinement
};

struct NccModelCreateParams
{
    int              num_levels{0}; // 0 = auto (1..10, top level >= 8 mask pixels)
    double           angle_start_rad{-std::numbers::pi};
    double           angle_extent_rad{2.0 * std::numbers::pi};
    double           angle_step_rad{0.0}; // 0 = auto, snapped to include 0.0
    NccMetric        metric{NccMetric::UsePolarity};
    ColorChannelMode channel_mode{ColorChannelMode::LuminanceGray};
};

struct NccModelResolvedParams
{
    int           num_levels{1};
    double        angle_start_rad{0.0};
    double        angle_extent_rad{0.0};
    double        angle_step_rad{0.0};
    Point2d       origin;
    RotatedRect2d bounding_box;
};

struct NccModelFindParams
{
    double        angle_start_rad{-std::numbers::pi};
    double        angle_extent_rad{2.0 * std::numbers::pi};
    double        min_score{0.5};
    int           num_matches{1}; // 0 = unlimited
    double        max_overlap{0.5};
    OverlapMetric overlap_metric{OverlapMetric::MinArea};
    NccSubPixel   sub_pixel{NccSubPixel::QuadraticInterpolation};
    int           num_levels{0};
    int           min_level{1};
    int           timeout_ms{0};
    int           max_parallelism{0};
    std::optional<cv::Rect> exclude{}; // Exclude source at IoU >= 0.5 before candidate limits
};

struct NccMatchResult
{
    Point2d     center;
    double      angle_rad{0.0};
    double      score{0.0}; // [0, 1] (or [-1, 1] when UsePolarity and min_score < 0)
    Transform2D alignment;  // Pure rigid ref -> cur
};

class INFERRT_VISION_API NccModel
{
public:
    NccModel();
    ~NccModel();
    NccModel(NccModel &&) noexcept;
    NccModel &operator=(NccModel &&) noexcept;
    NccModel(const NccModel &);
    NccModel &operator=(const NccModel &);

    static NccModel create(const cv::Mat &template_image, const cv::Mat &mask = {},
                           const NccModelCreateParams &params = {});

    std::vector<NccMatchResult> find(const cv::Mat &search_image, const NccModelFindParams &params = {},
                                     const cv::Mat &search_mask = {}) const;

    NccModelResolvedParams resolvedParams() const;
    bool                   empty() const noexcept;

    std::vector<std::uint8_t> serialize() const;
    static NccModel           deserialize(std::span<const std::uint8_t> bytes);

private:
    template<class, class, class>
    friend class ::irt::TemplateMatcher;
    struct Scene;
    std::shared_ptr<const Scene> prepareScene(const cv::Mat &image) const;
    std::vector<NccMatchResult> findScene(const Scene &scene, const NccModelFindParams &params,
                                      const cv::Mat &mask) const;

    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace irt::vision
