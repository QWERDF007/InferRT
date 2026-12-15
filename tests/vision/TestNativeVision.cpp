#include <gtest/gtest.h>
#include <inferrt/vision.hpp>
#include <opencv2/imgproc.hpp>

TEST(NativeVision, NccDiscardsConstantCoarseLevels)
{
    cv::Mat image(64, 64, CV_8U);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            image.at<uchar>(y, x) = ((x + y) % 2) * 255;
    auto model = irt::vision::NccModel::create(image);
    EXPECT_EQ(model.resolvedParams().num_levels, 1);
}

TEST(NativeVision, LineSamplingPreservesLargeInputs)
{
    std::vector<cv::Point2d> points;
    for (int i = 0; i < 50000; ++i)
        points.emplace_back(i, 2. * i + 3.);
    auto line = irt::vision::fitLine(points);
    ASSERT_TRUE(line);
    EXPECT_EQ(line->inlier_indices.size(), points.size());
    EXPECT_NEAR(line->rms, 0., 1e-6);
}

TEST(NativeVision, GaugeRejectsScale)
{
    irt::vision::MetrologyModel gauge;
    EXPECT_THROW(gauge.align(irt::vision::Transform2D::fromSimilarity(2., 0., 0., 0.)), irt::Exception);
}

TEST(NativeVision, LargeContourKeepsOriginalPixelCoordinates)
{
    cv::Mat sample = cv::Mat::zeros(141, 131, CV_8U);
    cv::rectangle(sample, {10, 12}, {117, 128}, 160, 3);
    cv::circle(sample, {32, 47}, 23, 255, -1);
    cv::Mat image = cv::Mat::zeros(282, 262, CV_8U);
    sample.copyTo(image(cv::Rect(33, 17, sample.cols, sample.rows)));
    auto matcher = irt::ShapeMatcher::learn(sample, {}, {.angle_extent_rad = 0});
    const irt::MatchOptions options{.min_score = .9, .top_k = 1};
    auto direct = matcher.find(image, options);
    auto scene = matcher.prepare(image);
    image.setTo(0);
    for (const auto &hits : {direct, scene.find(options)})
    {
        ASSERT_EQ(hits.size(), 1u);
        EXPECT_NEAR(hits.front().center.x, 98, 1);
        EXPECT_NEAR(hits.front().center.y, 87, 1);
        const auto origin = hits.front().transform.apply({0, 0});
        EXPECT_NEAR(origin.x, 33, 1);
        EXPECT_NEAR(origin.y, 17, 1);
    }
}

TEST(NativeVision, ExclusionPrecedesLimit)
{
    cv::Mat image = cv::Mat::zeros(96, 200, CV_8U);
    const cv::Rect roi(12, 16, 64, 64);
    cv::rectangle(image, {21, 28, 28, 39}, 230, -1);
    cv::circle(image, {54, 36}, 10, 140, -1);
    image(roi).copyTo(image(cv::Rect(112, 16, 64, 64)));
    auto matcher = irt::NccMatcher::learn(image, roi, {.angle_extent_rad = 0});
    auto hits = matcher.find(image, {.min_score = 0.7, .top_k = 1, .exclude = roi});
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_NEAR(hits.front().center.x, 143.5, 1);
    EXPECT_NEAR(hits.front().center.y, 47.5, 1);
    EXPECT_THROW(matcher.find(image, {.top_k = -1}), irt::Exception);
    auto shape = irt::ShapeMatcher::learn(image, roi, {.angle_extent_rad = 0}).prepare(image);
    auto ncc = matcher.prepare(image);
    image.setTo(0);
    image.release();
    const irt::MatchOptions options{.min_score = 0.7, .top_k = 1, .exclude = roi};
    for (const auto &row : {shape.find(options), ncc.find(options)})
    {
        ASSERT_EQ(row.size(), 1u);
        EXPECT_NEAR(row.front().center.x, 143.5, 1.5);
    }
    EXPECT_THROW(ncc.find({.top_k = -1}), irt::Exception);
}
