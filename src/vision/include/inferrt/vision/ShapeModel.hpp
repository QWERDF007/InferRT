#pragma once

#include <inferrt/vision/VisionTypes.hpp>

#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

namespace irt {
template<class, class, class>
class TemplateMatcher;
}

namespace irt::vision {

enum class ShapeMetric : std::uint8_t
{
    UsePolarity          = 0,
    IgnoreGlobalPolarity = 1,
    IgnoreLocalPolarity  = 2,
    IgnoreColorPolarity  = 3 // Di Zenzo multi-channel color structure tensor; degrades to IgnoreLocalPolarity on 1ch
};

enum class ShapeOptimization : std::uint8_t
{
    Auto                 = 0,
    None                 = 1,
    PointReductionLow    = 2,
    PointReductionMedium = 3,
    PointReductionHigh   = 4
};

enum class ShapeSubPixel : std::uint8_t
{
    None                 = 0,
    Interpolation        = 1, // 3D/4D quadratic score surface fit
    LeastSquares         = 2, // Robust IRLS normal-projection GN/LM (5 iters, tol 1e-3)
    LeastSquaresHigh     = 3, // 10 iters, tol 1e-4
    LeastSquaresVeryHigh = 4  // 20 iters, tol 1e-5
};

enum class OverlapMetric : std::uint8_t
{
    MinArea = 0, // Area(A intersect B) / min(Area(A), Area(B)) (HALCON/MERLIC default)
    IoU     = 1  // Area(A intersect B) / Area(A union B)
};

struct ShapeModelCreateParams
{
    int               num_levels{0}; // 0 = auto (1..10)
    double            angle_start_rad{-std::numbers::pi};
    double            angle_extent_rad{2.0 * std::numbers::pi};
    double            angle_step_rad{0.0}; // 0 = auto; grid always contains exact 0.0
    double            scale_min{1.0};
    double            scale_max{1.0};
    double            scale_step{0.0}; // 0 = auto when scale_max > scale_min
    int               max_features{0}; // 0 retains all selected edge features.
    ShapeOptimization optimization{ShapeOptimization::Auto};
    ShapeMetric       metric{ShapeMetric::UsePolarity};
    ColorChannelMode  channel_mode{ColorChannelMode::LuminanceGray};
    double            contrast_low{0.0};     // <= 0 = auto
    double            contrast_high{0.0};    // <= 0 = auto (if >0 and low==0 -> low=high)
    int               min_component_size{0}; // <= 0 = auto; halves per pyramid level
    double            min_contrast{0.0};     // <= 0 = auto noise floor
};

struct ShapeModelResolvedParams
{
    int           num_levels{1};
    double        angle_start_rad{0.0};
    double        angle_extent_rad{0.0};
    double        angle_step_rad{0.0};
    double        scale_min{1.0};
    double        scale_max{1.0};
    double        scale_step{0.0};
    double        contrast_low{0.0};
    double        contrast_high{0.0};
    int           min_component_size{1};
    double        min_contrast{0.0};
    Point2d       origin;       // Domain center of gravity in template image coordinates
    RotatedRect2d bounding_box; // Tight oriented bounding box in model coordinates
    int           level1_feature_count{0};
};

struct ShapeModelFindParams
{
    double        angle_start_rad{-std::numbers::pi};
    double        angle_extent_rad{2.0 * std::numbers::pi};
    double        scale_min{1.0};
    double        scale_max{1.0};
    double        min_score{0.5};
    int           num_matches{1};   // 0 = unlimited
    double        max_overlap{0.5}; // [0, 1]
    OverlapMetric overlap_metric{OverlapMetric::MinArea};
    ShapeSubPixel sub_pixel{ShapeSubPixel::LeastSquares};
    int           max_deformation{0}; // [0, 32] px normal search allowance during LS refinement
    int           num_levels{0};      // 0 = use model's highest level
    int           min_level{1};       // >= 1 normal; < 0 increased tolerance mode (stops at lowest level with hit)
    double        greediness{0.8};    // [0, 1]; 0 = exact safe upper-bound pruning
    bool          border_shape_models{false};
    int           timeout_ms{0};      // 0 = no timeout
    int           max_parallelism{0}; // 0 = auto, 1 = serial
    std::optional<cv::Rect> exclude{}; // Exclude source at IoU >= 0.5 before candidate limits
};

struct ShapeMatchResult
{
    Point2d     center;         // Subpixel model origin in search image (x, y)
    double      angle_rad{0.0}; // Positive CW in image coordinates
    double      scale{1.0};
    double      score{0.0};           // [0, 1]
    Transform2D alignment;            // Pure rigid ref -> cur (det == 1, even when scale != 1)
    Transform2D similarity_transform; // Scaled ref -> cur (for model contour overlay)
};

class INFERRT_VISION_API ShapeModel
{
public:
    ShapeModel();
    ~ShapeModel();
    ShapeModel(ShapeModel &&) noexcept;
    ShapeModel &operator=(ShapeModel &&) noexcept;
    ShapeModel(const ShapeModel &);
    ShapeModel &operator=(const ShapeModel &);

    static ShapeModel create(const cv::Mat &template_image, const cv::Mat &mask = {},
                             const ShapeModelCreateParams &params = {});

    std::vector<ShapeMatchResult> find(const cv::Mat &search_image, const ShapeModelFindParams &params = {},
                                       const cv::Mat &search_mask = {}) const;

    // Model contour chains at pyramid level (1-based) in model-origin-centered coordinates
    std::vector<std::vector<Point2d>> modelContours(int level = 1) const;
    ShapeModelResolvedParams          resolvedParams() const;
    bool                              empty() const noexcept;

    std::vector<std::uint8_t> serialize() const;
    static ShapeModel         deserialize(std::span<const std::uint8_t> bytes);

private:
    template<class, class, class>
    friend class ::irt::TemplateMatcher;
    struct Scene;
    std::shared_ptr<const Scene> prepareScene(const cv::Mat &image) const;
    std::vector<ShapeMatchResult> findScene(const Scene &scene, const ShapeModelFindParams &params,
                                      const cv::Mat &mask) const;

    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace irt::vision
