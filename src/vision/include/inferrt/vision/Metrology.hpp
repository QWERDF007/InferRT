#pragma once

#include <inferrt/vision/Caliper.hpp>
#include <inferrt/vision/GeometryFit.hpp>

#include <memory>
#include <vector>

namespace irt::vision {

enum class MetrologyTransition : std::uint8_t
{
    All      = 0,
    Positive = 1,
    Negative = 2,
    Uniform  = 3 // Extract both, fit positive and negative subsets independently
};

struct MetrologyObjectParams
{
    CircleFitAlgorithm  circle_fit{CircleFitAlgorithm::GeometricTukey};
    double              measure_length1{20.0};
    double              measure_length2{5.0};
    double              measure_distance{10.0}; // Used when num_measures <= 0
    int                 num_measures{0};        // > 0 overrides measure_distance
    double              measure_sigma{1.0};
    double              measure_threshold{30.0};
    MetrologyTransition transition{MetrologyTransition::All};
    EdgeSelect          select{EdgeSelect::All};
    InterpolationMode   interpolation{InterpolationMode::Bilinear};
    SubpixelPeakMode    subpixel_mode{SubpixelPeakMode::GaussianZeroCrossing};
    double              sample_step{0.5};
    bool                contrast_normalized{true};
    double              min_score{0.7};
    int                 num_instances{1};
    double              distance_threshold{3.5};
    int                 max_num_iterations{-1};
    std::uint32_t       rand_seed{42};
    bool                instances_outside_measure_regions{false};
    bool                adaptive_refine_pass{false}; // Optional 2-pass caliper re-alignment for large tilt/offset
    ColorChannelMode    channel_mode{ColorChannelMode::LuminanceGray};
};

struct MetrologyLineResult
{
    Segment2d            segment;
    double               nx{0.0};
    double               ny{0.0};
    double               dist{0.0};
    double               score{0.0}; // used_edges.size() / total_calipers
    double               rms{0.0};
    std::vector<Point2d> used_edges;
    int                  positive_edges{0};
    int                  negative_edges{0};
};

struct MetrologyCircleResult
{
    Circle2d             circle;
    double               score{0.0};
    double               rms{0.0};
    double               angular_coverage_deg{0.0};
    std::vector<Point2d> used_edges;
    std::vector<double>  edge_angles_deg;
    std::vector<double>  edge_offsets;
    int                  positive_edges{0};
    int                  negative_edges{0};
};

class INFERRT_VISION_API MetrologyModel
{
public:
    MetrologyModel();
    ~MetrologyModel();
    MetrologyModel(MetrologyModel &&) noexcept;
    MetrologyModel &operator=(MetrologyModel &&) noexcept;
    MetrologyModel(const MetrologyModel &)            = delete;
    MetrologyModel &operator=(const MetrologyModel &) = delete;

    void setImageSize(cv::Size image_size);
    int  addLineMeasure(Point2d begin, Point2d end, const MetrologyObjectParams &params = {});
    int  addCircleMeasure(Point2d center, double radius, const MetrologyObjectParams &params = {},
                          double start_phi_rad = 0.0, double end_phi_rad = 6.283185307179586, bool clockwise = true);
    void align(const Transform2D &ref_to_cur);
    void apply(const cv::Mat &image);

    std::vector<MeasureRectangle2>     measureRegions(int object_index) const;
    std::vector<MetrologyLineResult>   lineResults(int object_index) const;
    std::vector<MetrologyCircleResult> circleResults(int object_index) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::vision
