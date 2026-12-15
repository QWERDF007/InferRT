#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/vision/GeometryFit.hpp>

#include <cmath>
#include <limits>
#include <numbers>
namespace v = irt::vision;

TEST(GeometryFit, RejectsInvalidAlgorithmsAndNonfiniteGates)
{
    const std::vector<v::Point2d> points{{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(v::fitLine(points, {.algorithm = static_cast<v::LineFitAlgorithm>(255), .iterations = 0}),
                 irt::Exception);
    EXPECT_THROW(v::fitCircle(points, {.algorithm = static_cast<v::CircleFitAlgorithm>(255)}), irt::Exception);
    EXPECT_THROW(v::fitLine(points, {.distance_threshold = nan}), irt::Exception);
    EXPECT_THROW(v::fitCircle(points, {.max_rms = nan}), irt::Exception);
    EXPECT_THROW(v::fitCircle(points, {.clipping_factor = 0}), irt::Exception);
    EXPECT_THROW(v::fitLine(points, {.iterations = -1}), irt::Exception);
}

TEST(GeometryFit, SamplingPreservesSourceIndicesEndpointsAndArcDirection)
{
    std::vector<v::Point2d> line, arc;
    for (int i = 0; i < 15; ++i)
    {
        line.emplace_back(i, 3);
        const double angle = (i - 7) * std::numbers::pi / 180;
        arc.emplace_back(5 + 20 * std::cos(angle), 8 + 20 * std::sin(angle));
    }
    const std::vector<std::size_t> expected{2, 4, 7, 9, 12};
    line.front().y = 99;
    line.back().y = -7;
    line[5].y = 1e6;
    arc[5] = {1e6, -1e6};
    for (auto algo : {v::LineFitAlgorithm::Tukey, v::LineFitAlgorithm::MsacLoRansac})
    {
        auto l = v::fitLine(line, {.algorithm = algo, .max_num_points = 5, .clipping_end_points = 2});
        ASSERT_TRUE(l);
        EXPECT_EQ(l->inlier_indices, expected);
        EXPECT_NEAR(l->start.x, 0, 1e-10);
        EXPECT_NEAR(l->end.x, 14, 1e-10);
        EXPECT_NEAR(l->end.y, 3, 1e-10);
    }
    for (auto algo : {v::CircleFitAlgorithm::GeometricTukey, v::CircleFitAlgorithm::MsacLoRansac})
    {
        auto c = v::fitCircle(arc, {.algorithm = algo, .max_num_points = 5, .clipping_end_points = 2});
        ASSERT_TRUE(c);
        EXPECT_EQ(c->inlier_indices, expected);
        EXPECT_NEAR(c->radius, 20, 1e-6);
        EXPECT_NEAR(c->angular_coverage_deg, 10, 1e-6);
        EXPECT_TRUE(c->clockwise);
    }
    arc[5].x = std::numeric_limits<double>::infinity();
    EXPECT_THROW(v::fitCircle(arc, {.max_num_points = 5, .clipping_end_points = 2}), irt::Exception);
    EXPECT_FALSE(v::fitLine(line, {.clipping_end_points = 8}));
    EXPECT_FALSE(v::fitCircle(line, {.clipping_end_points = 7}));
}

TEST(GeometryFit, DegenerateSamplesReturnNoModel)
{
    const std::vector<v::Point2d> fractional(10, {.1, .3});
    EXPECT_FALSE(v::fitLine(fractional));
    EXPECT_FALSE(v::fitCircle(fractional));
    const std::vector<v::Point2d> repeated(12, {3., 5.});
    EXPECT_FALSE(v::fitLine(repeated));
    EXPECT_FALSE(v::fitCircle(repeated));
    const std::vector<v::Point2d> collinear{{1, 3}, {2, 4}, {3, 5}, {4, 6}};
    EXPECT_FALSE(v::fitCircle(collinear));
}

TEST(GeometryFit, AngularCoverageRejectsInvalidAnglesAndPreservesInput)
{
    const std::vector<double> angles{359, -2, 362, 0};
    EXPECT_DOUBLE_EQ(v::computeAngularCoverageDeg(angles), 4);
    EXPECT_EQ(angles.front(), 359);
    const std::vector<double> bad{0, std::numeric_limits<double>::infinity()};
    EXPECT_THROW(v::computeAngularCoverageDeg(bad), irt::Exception);
}

TEST(GeometryFit, FortyPercentOutliersAndShortArc)
{
    std::vector<v::Point2d> circle, line;
    for (int i = 0; i < 60; ++i)
    {
        double a = i * std::numbers::pi / 177;
        circle.emplace_back(17 + 35 * std::cos(a), -4 + 35 * std::sin(a));
        line.emplace_back(i, 8 + 2 * i);
    }
    for (int i = 0; i < 40; ++i)
    {
        circle.emplace_back(3 * i, 80 + i % 7);
        line.emplace_back(i, 50 - i % 11);
    }
    v::CircleFitParams cp;
    cp.algorithm          = v::CircleFitAlgorithm::MsacLoRansac;
    cp.distance_threshold = 0.2;
    auto c                = v::fitCircle(circle, cp);
    ASSERT_TRUE(c);
    EXPECT_NEAR(c->radius, 35, 0.05);
    EXPECT_NEAR(c->angular_coverage_deg, 60, 0.1);
    v::LineFitParams lp;
    lp.algorithm          = v::LineFitAlgorithm::MsacLoRansac;
    lp.distance_threshold = 0.2;
    auto l                = v::fitLine(line, lp);
    ASSERT_TRUE(l);
    EXPECT_NEAR(std::abs(l->dist), 8 / std::sqrt(5.), 0.05);
}

TEST(GeometryFit, OneBorderLeavesTangentialTranslationZero)
{
    std::vector<v::Segment2d> ref{
        {{2, 5}, {12, 5}}
    },
        cur{{{22, 9}, {32, 9}}};
    auto fit = v::segmentsToRigidTransform2D(ref, cur);
    ASSERT_TRUE(fit);
    EXPECT_EQ(fit->effective_rank, 1);
    EXPECT_NEAR(fit->transform.m[2], 0, 1e-9);
    EXPECT_NEAR(fit->transform.m[5], 4, 1e-9);
}

TEST(GeometryFit, DirectedSegmentsChooseTheObservedRotation)
{
    std::vector<v::Segment2d> ref{
        {{1119.98, 1590.72}, {1579.99, 1637.68}},
        {{2094.23, 700.029}, {1998.77, 1600.05}}
    };
    std::vector<v::Segment2d> cur{
        {{1120.15, 1633.15},  {1579.98, 1631.5}},
        {{2051.31, 699.846}, {2048.05, 1600.18}}
    };
    auto result = v::segmentsToRigidTransform2D(ref, cur);
    ASSERT_TRUE(result);
    EXPECT_NEAR(result->transform.rotationRad(), -.103, .005);
}

TEST(GeometryFit, ExactBordersRecoverRigidPoseAndParallelBordersLeaveTangentFree)
{
    const std::vector<v::Segment2d> original{
        {{10, 13}, {45, 13}},
        {  {8, 2},  {8, 57}}
    };
    const auto                truth = v::Transform2D::fromRigid(.16, 7.2, -4.3);
    std::vector<v::Segment2d> observed;
    for (const auto &edge : original) observed.push_back({truth.apply(edge.start), truth.apply(edge.end)});
    auto fit = v::segmentsToRigidTransform2D(original, observed);
    ASSERT_TRUE(fit);
    EXPECT_EQ(fit->effective_rank, 2);
    EXPECT_LT(fit->max_residual, 1e-6);
    for (int i = 0; i < 6; ++i) EXPECT_NEAR(fit->transform.m[i], truth.m[i], 1e-6);
    const std::vector<v::Segment2d> parallel{
        { {3, 4},  {32, 4}},
        {{3, 20}, {32, 20}}
    };
    observed.clear();
    for (const auto &e : parallel) observed.push_back({e.start + v::Point2d(8, 3), e.end + v::Point2d(8, 3)});
    fit = v::segmentsToRigidTransform2D(parallel, observed);
    ASSERT_TRUE(fit);
    EXPECT_EQ(fit->effective_rank, 1);
    EXPECT_NEAR(fit->transform.m[2], 0, 1e-9);
    EXPECT_NEAR(fit->transform.m[5], 3, 1e-9);
}

TEST(GeometryFit, ParallelLinesRejectUnderdeterminedSimilarityAndAffine)
{
    std::vector<v::PointLineCorrespondence> parallel;
    for (int i = 0; i < 6; ++i)
    {
        parallel.push_back({{double(i * 10), 0.0}, {double(i * 10), 4.0}, {double(i * 10 + 20), 4.0}, 1.0});
    }
    for (auto type : {v::TransformFitType::Similarity, v::TransformFitType::Affine})
    {
        auto fit = v::pointLineToTransform2D(parallel, {.type = type});
        EXPECT_FALSE(fit.has_value()) << "Underdetermined parallel lines must not yield singular transform";
    }
    // Well-constrained similarity (3 edges of a rectangle scaled 2x) succeeds with positive determinant.
    std::vector<v::PointLineCorrespondence> ortho{
        {{0, 0},   {10, 5},  {50, 5},  1.0},
        {{20, 0},  {10, 5},  {50, 5},  1.0},
        {{0, 0},   {10, 5},  {10, 45}, 1.0},
        {{0, 20},  {10, 5},  {10, 45}, 1.0},
        {{20, 0},  {50, 5},  {50, 45}, 1.0},
        {{20, 20}, {50, 5},  {50, 45}, 1.0},
    };
    auto sim_fit = v::pointLineToTransform2D(ortho, {.type = v::TransformFitType::Similarity});
    ASSERT_TRUE(sim_fit);
    EXPECT_GT(sim_fit->transform.determinant(), 0.0);
}

TEST(GeometryFit, HugeCoordinatesDoNotProduceNonfiniteCircleOrInliers)
{
    // Coordinates ~1e160 cause u.dot(u) overflow to Inf and Inf-Inf=NaN in 3-pt circumcircle.
    const std::vector<v::Point2d> huge{
        {1e160, 0.0},
        {0.0, 1e160},
        {-1e160, 0.0},
        {0.0, -1e160},
        {1e160, 1.0},
    };
    v::CircleFitParams cp;
    cp.algorithm = v::CircleFitAlgorithm::MsacLoRansac;
    auto c = v::fitCircle(huge, cp);
    if (c)
    {
        EXPECT_TRUE(std::isfinite(c->center.x));
        EXPECT_TRUE(std::isfinite(c->center.y));
        EXPECT_TRUE(std::isfinite(c->radius));
        EXPECT_TRUE(std::isfinite(c->rms));
    }
}
