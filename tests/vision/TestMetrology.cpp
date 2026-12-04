#include <gtest/gtest.h>
#include <inferrt/vision/Metrology.hpp>
namespace v = irt::vision;

TEST(Metrology, MeasuresOnlyTheRequestedTransition)
{
    cv::Mat im(100, 160, CV_8UC1, cv::Scalar(20));
    im.rowRange(35, 55).setTo(180);
    v::MetrologyModel m;
    m.setImageSize(im.size());
    v::MetrologyObjectParams p;
    p.transition      = v::MetrologyTransition::Negative;
    p.measure_length1 = 20;
    p.measure_length2 = 2;
    auto id           = m.addLineMeasure({20, 46}, {140, 46}, p);
    m.apply(im);
    auto r = m.lineResults(id);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_NEAR(r[0].segment.start.y, 54.5, 0.02);
    EXPECT_NEAR(r[0].score, 1, 0.01);
    EXPECT_EQ(r[0].used_edges.size(), m.measureRegions(id).size());
}

TEST(Metrology, AdaptiveCalipersMeasureFifteenDegreeBorder)
{
    const double slope = std::tan(15 * CV_PI / 180);
    cv::Mat      image(130, 190, CV_8U);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            image.at<uchar>(y, x) = cv::saturate_cast<uchar>(125 + 90 * std::tanh(y - 61.3 - slope * (x - 95)));
    v::MetrologyModel model;
    model.setImageSize(image.size());
    v::MetrologyObjectParams p;
    p.adaptive_refine_pass = true;
    p.transition           = v::MetrologyTransition::Positive;
    p.measure_length1      = 24;
    auto id                = model.addLineMeasure({28, 61}, {162, 61}, p);
    model.apply(image);
    auto line = model.lineResults(id);
    ASSERT_EQ(line.size(), 1u);
    for (auto q : {line[0].segment.start, line[0].segment.end}) EXPECT_NEAR(q.y, 61.3 + slope * (q.x - 95), .15);
}
