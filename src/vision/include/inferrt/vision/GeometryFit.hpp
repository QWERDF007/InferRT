#pragma once

#include <inferrt/vision/VisionTypes.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace irt::vision {

enum class LineFitAlgorithm : std::uint8_t
{
    Regression   = 0, // Orthogonal Total Least Squares (TLS)
    Huber        = 1, // IRLS Huber weights
    Tukey        = 2, // IRLS Tukey biweight (redescending)
    Drop         = 3, // Iterative outlier dropping by clipping_factor * robust_sigma
    Gauss        = 4, // Gaussian weight decay around mean distance
    MsacLoRansac = 5  // Deterministic MSAC + Local-Optimization RANSAC + TLS refit
};

struct LineFitParams
{
    LineFitAlgorithm algorithm{LineFitAlgorithm::Tukey};
    int              max_num_points{-1};      // -1 = all points; >= 2 uniform subsampling
    int              clipping_end_points{0};  // Exclude N points from start & end during fit (still used for endpoints)
    int              iterations{5};           // IRLS iterations
    double           clipping_factor{2.0};    // Typical: 1.0 (Huber/Drop), 2.0 (Tukey)
    double           distance_threshold{2.0}; // Inlier orthogonal threshold in px (for MsacLoRansac & inlier reporting)
    int              max_ransac_iterations{-1}; // -1 = adaptive bound up to 2000
    std::uint32_t    rand_seed{42};             // Deterministic when != 0
};

struct LineFitResult
{
    Point2d                  start;
    Point2d                  end;
    double                   nx{0.0}; // Unit normal x: nx*x + ny*y = dist
    double                   ny{0.0}; // Unit normal y
    double                   dist{0.0};
    double                   rms{0.0}; // RMS orthogonal distance of inliers
    double                   max_residual{0.0};
    std::vector<std::size_t> inlier_indices;
};

enum class CircleFitAlgorithm : std::uint8_t
{
    AlgebraicHyper = 0, // HyperSVD unbiased algebraic fit (Al-Sharadqah & Chernov 2009)
    AlgebraicHuber = 1, // IRLS Huber weighted Hyper/Taubin algebraic fit
    AlgebraicTukey = 2, // IRLS Tukey weighted algebraic fit
    GeometricLM    = 3, // HyperSVD init + damped Levenberg-Marquardt geometric distance
    GeometricHuber = 4, // HyperSVD init + Huber IRLS LM
    GeometricTukey = 5, // HyperSVD init + Tukey biweight IRLS LM
    MsacLoRansac   = 6  // Deterministic 3-pt MSAC + LO-RANSAC + final inlier LM refit
};

struct CircleFitParams
{
    CircleFitAlgorithm algorithm{CircleFitAlgorithm::GeometricTukey};
    int                max_num_points{-1};
    double             max_closure_dist{0.0};
    int                clipping_end_points{0};
    int                iterations{5};
    double             clipping_factor{2.0};
    double             max_rms{1.0e9};          // Optional post-fit RMS rejection gate
    double             distance_threshold{2.0}; // For MsacLoRansac & final inlier tagging
    int                max_ransac_iterations{-1};
    std::uint32_t      rand_seed{42};
};

struct CircleFitResult
{
    Point2d                  center;
    double                   radius{0.0};
    double                   start_phi_rad{0.0};
    double                   end_phi_rad{0.0};
    bool                     closed{true};
    bool                     clockwise{true};
    double                   rms{0.0};
    double                   max_residual{0.0};
    double                   angular_coverage_deg{0.0};
    std::vector<std::size_t> inlier_indices;
};

enum class TransformFitType : std::uint8_t
{
    Translation = 0,
    Rigid       = 1,
    Similarity  = 2,
    Affine      = 3
};

struct PointLineCorrespondence
{
    Point2d point;   // Reference point p_k
    Point2d line_p1; // First point on target line l_k
    Point2d line_p2; // Second point on target line l_k
    double  weight{1.0};
};

struct PointLineFitOptions
{
    TransformFitType type{TransformFitType::Rigid};
    bool             robust{false};          // Enable Huber IRLS over correspondences (useful for 3+ borders)
    double           huber_delta{1.5};       // Pixels
    double           min_angle_sine{1.0e-3}; // Rank-2 threshold for normal matrix H
    double           max_rms_residual{-1.0}; // < 0 disables rejection; >= 0 rejects inconsistent/wrong-size parts
};

struct PointLineFitResult
{
    Transform2D transform;
    double      rms_residual{0.0};
    double      max_residual{0.0};
    double      condition_number{1.0}; // sqrt(lambda_max / lambda_min) of translation normal matrix; inf if rank < 2
    int         effective_rank{0};     // 1 for single/parallel edges, 2 for non-parallel edges
};

INFERRT_VISION_API std::optional<LineFitResult> fitLine(std::span<const Point2d> points,
                                                        const LineFitParams     &params = {});
INFERRT_VISION_API std::optional<CircleFitResult> fitCircle(std::span<const Point2d> points,
                                                            const CircleFitParams   &params = {});
INFERRT_VISION_API double                         computeAngularCoverageDeg(std::span<const double> angles_deg);

INFERRT_VISION_API std::optional<PointLineFitResult> pointLineToTransform2D(
    std::span<const PointLineCorrespondence> correspondences, const PointLineFitOptions &options = {});

// Convenience wrapper matching reference segments <-> found segments (2 endpoints per segment)
INFERRT_VISION_API std::optional<PointLineFitResult> segmentsToRigidTransform2D(
    std::span<const Segment2d> reference_segments, std::span<const Segment2d> found_segments,
    const PointLineFitOptions &options = {});

// Exact rigid transform mapping (ref_point, ref_angle_rad) -> (cur_point, cur_angle_rad)
INFERRT_VISION_API Transform2D vectorAngleToRigid(Point2d ref_point, double ref_angle_rad, Point2d cur_point,
                                                  double cur_angle_rad) noexcept;

} // namespace irt::vision
