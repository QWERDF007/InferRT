#pragma once

#include <inferrt/vision/VisionTypes.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace irt::vision {

enum class EdgeTransition : std::uint8_t
{
    All      = 0,
    Positive = 1, // Dark -> Light along caliper major axis
    Negative = 2  // Light -> Dark along caliper major axis
};

enum class EdgeSelect : std::uint8_t
{
    All       = 0,
    First     = 1,
    Last      = 2,
    Strongest = 3,
    Nearest   = 4 // Closest to caliper center (offset == 0)
};

enum class SubpixelPeakMode : std::uint8_t
{
    Parabolic            = 0, // 3-point quadratic fit on 1st derivative
    GaussianZeroCrossing = 1, // Linear interpolation of 2nd-derivative zero-crossing near 1st-derivative extremum
    CubicSpline          = 2  // 4-point local cubic extrema on 1st derivative (reduces pixel-locking bias)
};

enum class PairTransition : std::uint8_t
{
    All               = 0,
    Positive          = 1, // Bright object: Positive then Negative
    Negative          = 2, // Dark object: Negative then Positive
    AllStrongest      = 3, // Compress same-polarity runs to strongest before pairing
    PositiveStrongest = 4,
    NegativeStrongest = 5
};

struct MeasureRectangle2
{
    Point2d           center;
    double            angle_rad{0.0}; // Major scan axis direction in image (x right, y down), positive CW
    double            length1{20.0};  // Half length along scan axis (must be >= 1.0)
    double            length2{5.0};   // Half width perpendicular to scan axis (tangential averaging, >= 0.0)
    InterpolationMode interpolation{InterpolationMode::Bilinear};
};

struct MeasurePosParams
{
    double           sigma{1.0};      // [0.4, 100.0]
    double           threshold{30.0}; // Minimum edge amplitude (>= 0.0)
    EdgeTransition   transition{EdgeTransition::All};
    EdgeSelect       select{EdgeSelect::All};
    SubpixelPeakMode subpixel_mode{SubpixelPeakMode::GaussianZeroCrossing};
    double           sample_step{0.5};          // Sampling step along scan axis in pixels (0.25..1.0)
    bool             contrast_normalized{true}; // True: step height H -> peak amplitude H (HALCON-consistent)
    ColorChannelMode channel_mode{ColorChannelMode::LuminanceGray};
};

struct MeasurePairsParams
{
    double           sigma{1.0};
    double           threshold{30.0};
    PairTransition   transition{PairTransition::AllStrongest};
    EdgeSelect       select{EdgeSelect::All}; // All / First / Last applied to extracted pairs
    SubpixelPeakMode subpixel_mode{SubpixelPeakMode::GaussianZeroCrossing};
    double           sample_step{0.5};
    bool             contrast_normalized{true};
    ColorChannelMode channel_mode{ColorChannelMode::LuminanceGray};
};

struct Edge1D
{
    Point2d position;              // Subpixel image coordinates on caliper major axis
    double  offset{0.0};           // Signed distance from caliper center along scan axis [-length1, +length1]
    double  amplitude{0.0};        // Signed amplitude (>0 dark->light, <0 light->dark)
    double  distance_to_next{0.0}; // Distance to next returned edge (0 for last edge)
};

struct EdgePair1D
{
    Edge1D first;
    Edge1D second;
    double intra_distance{0.0}; // second.offset - first.offset (object width)
    double inter_distance{0.0}; // next.first.offset - second.offset (gap to next pair, 0 for last)
};

struct EdgePairMeasurement
{
    std::vector<EdgePair1D> pairs;
    int                     unpaired_count{};
};

struct IntensityProfile1D
{
    double              step{0.5};
    double              half_length{0.0};
    std::vector<double> values; // NaN indicates out-of-image slice
};

// Reusable precomputed 1D caliper handle (PIMPL). Thread-safe for concurrent const calls.
class INFERRT_VISION_API CaliperHandle
{
public:
    CaliperHandle(const MeasureRectangle2 &rect, cv::Size image_size, double sample_step = 0.5);
    ~CaliperHandle();
    CaliperHandle(CaliperHandle &&) noexcept;
    CaliperHandle &operator=(CaliperHandle &&) noexcept;
    CaliperHandle(const CaliperHandle &)            = delete;
    CaliperHandle &operator=(const CaliperHandle &) = delete;

    const MeasureRectangle2 &geometry() const noexcept;
    cv::Size                 imageSize() const noexcept;

    IntensityProfile1D      sampleProfile(const cv::Mat &gray8) const;
    // The handle fixes the sampling grid. Explicit options must agree with its step.
    std::vector<Edge1D>     measurePos(const cv::Mat &image) const;
    std::vector<Edge1D>     measurePos(const cv::Mat &image, const MeasurePosParams &params) const;
    EdgePairMeasurement     measurePairResult(const cv::Mat &image) const;
    EdgePairMeasurement     measurePairResult(const cv::Mat &image, const MeasurePairsParams &params) const;
    std::vector<EdgePair1D> measurePairs(const cv::Mat &image) const;
    std::vector<EdgePair1D> measurePairs(const cv::Mat &image, const MeasurePairsParams &params) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stateless convenience & shared low-level primitives (reused by VisionTools EasyTouch probes)
INFERRT_VISION_API std::vector<double> analyticGaussianDerivativeKernel(double sigma, double step,
                                                                        bool contrast_normalized = true);
INFERRT_VISION_API std::vector<double> analyticGaussianSecondDerivativeKernel(double sigma, double step);
INFERRT_VISION_API std::vector<double> convolveProfileValid(const IntensityProfile1D  &profile,
                                                            const std::vector<double> &kernel);
INFERRT_VISION_API IntensityProfile1D  sampleIntensityProfile(const cv::Mat &gray8, Point2d center,
                                                              Point2d scan_direction, double half_length,
                                                              Point2d average_direction, double average_half_width,
                                                              double            step   = 0.5,
                                                              InterpolationMode interp = InterpolationMode::Bilinear,
                                                              std::size_t       sample_budget = 8'000'000);
INFERRT_VISION_API std::vector<Edge1D> measurePos(const cv::Mat &image, const MeasureRectangle2 &rect,
                                                  const MeasurePosParams &params = {});
INFERRT_VISION_API std::vector<EdgePair1D> measurePairs(const cv::Mat &image, const MeasureRectangle2 &rect,
                                                        const MeasurePairsParams &params = {});

} // namespace irt::vision
