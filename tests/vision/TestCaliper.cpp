#include <gtest/gtest.h>
#include <inferrt/vision/Caliper.hpp>
#include <opencv2/core.hpp>

namespace v = irt::vision;

TEST(Caliper, FindsSignedSubpixelEdgesAndBandWidths)
{
    cv::Mat image(41, 161, CV_8UC1, cv::Scalar(20));
    image.colRange(50, 70).setTo(120);
    image.colRange(90, 110).setTo(120);
    v::MeasureRectangle2 band{
        {80, 20},
        0.0,
        65,
        3
    };
    v::MeasurePosParams options;
    options.sample_step = 1;
    for (const double sigma : {0.6, 1.0, 2.0})
    {
        options.sigma = sigma;
        auto edges    = v::measurePos(image, band, options);
        ASSERT_EQ(edges.size(), 4u);
        EXPECT_NEAR(edges[0].position.x, 49.5, 0.01);
        EXPECT_NEAR(edges[0].position.y, 20, 0.01);
        EXPECT_NEAR(edges[0].amplitude, 100, 2);
        EXPECT_NEAR(edges[1].amplitude, -100, 2);
    }
    v::MeasurePairsParams pairing;
    pairing.transition = v::PairTransition::PositiveStrongest;
    const auto pairs   = v::measurePairs(image, band, pairing);
    ASSERT_EQ(pairs.size(), 2u);
    EXPECT_NEAR(pairs[0].intra_distance, 20, 0.01);
    EXPECT_NEAR(pairs[0].inter_distance, 20, 0.01);
}

TEST(Caliper, IsolatedStepPreservesContrastAcrossFilterScales)
{
    cv::Mat image(21, 193, CV_8U, cv::Scalar(22));
    image.colRange(97, image.cols).setTo(172);
    v::MeasureRectangle2 band{
        {96, 10},
        0,
        80,
        3
    };
    v::MeasurePosParams p;
    for (double sigma : {.6, 1., 2., 4., 8.})
    {
        p.sigma    = sigma;
        auto edges = v::measurePos(image, band, p);
        ASSERT_EQ(edges.size(), 1u) << sigma;
        EXPECT_LT(std::abs(edges[0].position.x - 96.5), .01) << sigma;
        EXPECT_LT(std::abs(edges[0].amplitude / 150. - 1), .02) << sigma;
    }
}
