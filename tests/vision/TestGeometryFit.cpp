#include <gtest/gtest.h>
#include <inferrt/vision/GeometryFit.hpp>

#include <cmath>
#include <numbers>
namespace v = irt::vision;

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
