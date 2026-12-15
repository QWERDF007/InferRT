#include <gtest/gtest.h>
#include <inferrt/vision/Metrology.hpp>
#include <inferrt/vision.hpp>
#include <opencv2/imgproc.hpp>
namespace v = irt::vision;

TEST(Metrology, InvalidChannelCannotSilentlyMeasureBlue)
{
    const auto invalid = static_cast<v::ColorChannelMode>(255);
    for (int type : {CV_8UC1, CV_8UC3, CV_8UC4})
    {
        cv::Mat image(100, 160, type, cv::Scalar::all(20));
        image.rowRange(35, 55).setTo(cv::Scalar(180));
        EXPECT_THROW(v::extractSingleChannel8U(image, invalid), irt::Exception);
        v::MetrologyObjectParams options;
        options.channel_mode = invalid;
        irt::Inspection inspection;
        inspection.add("line", irt::LineGauge({20, 35}, {140, 35}, options), {-1, 1});
        EXPECT_THROW(inspection.run(image), irt::Exception);
    }
}

TEST(Inspection, MixedChannelsRespectPolarityAndFrameLifetime)
{
    cv::Mat storage(120, 200, CV_8UC4, cv::Scalar::all(10));
    auto image = storage(cv::Rect(8, 4, 160, 100));
    image.rowRange(30, 60).setTo(cv::Scalar(210, 10, 10, 255));
    image.rowRange(60, 70).setTo(cv::Scalar(10, 10, 220, 255));
    v::MetrologyObjectParams blue, red;
    blue.channel_mode = v::ColorChannelMode::Channel0;
    blue.transition = v::MetrologyTransition::Positive;
    red.channel_mode = v::ColorChannelMode::ChannelRed;
    red.transition = v::MetrologyTransition::Negative;
    const irt::LineGauge top({20, 30}, {140, 30}, blue);
    const irt::LineGauge bottom({20, 70}, {140, 70}, red);
    const irt::DistanceGauge span{top, bottom};
    irt::Inspection task;
    task.add("top", top, {-1, 1});
    task.add("span", span, {39.9, 40.1});
    task.add("bottom", bottom, {-1, 1});
    const auto description = task.explain();
    const auto span_start = description.find("span / DistanceGauge");
    ASSERT_NE(span_start, std::string::npos);
    const auto span_text = description.substr(span_start, description.find('\n', span_start) - span_start);
    EXPECT_NE(span_text.find("first.channel=channel0"), std::string::npos);
    EXPECT_NE(span_text.find("second.channel=red"), std::string::npos);
    v::MetrologyModel model;
    auto a = model.addLineMeasure(top.start(), top.end(), blue);
    auto b = model.addLineMeasure(bottom.start(), bottom.end(), red);
    model.apply(image);
    ASSERT_EQ(model.lineResults(a).size(), 1u);
    ASSERT_EQ(model.lineResults(b).size(), 1u);
    EXPECT_NEAR(model.lineResults(a).front().segment.start.y, 29.5, .02);
    EXPECT_NEAR(model.lineResults(b).front().segment.start.y, 69.5, .02);
    auto result = task.run(image);
    EXPECT_EQ(result.decision, irt::Decision::Accept);
    auto measured = span.measure(image);
    ASSERT_TRUE(measured.valid());
    EXPECT_NEAR(*measured.value, 40, .02);
    image.setTo(cv::Scalar::all(0));
    model.apply(image);
    EXPECT_TRUE(model.lineResults(a).empty());
    EXPECT_TRUE(model.lineResults(b).empty());
    EXPECT_EQ(task.run(image).decision, irt::Decision::Review);
    EXPECT_TRUE(std::get<irt::LinearMeasurement>(result["span"]).valid());
}

TEST(Metrology, ChangingPoseOrFailingApplyInvalidatesOldObservations)
{
    cv::Mat im(100, 160, CV_8UC1, cv::Scalar(20));
    im.rowRange(35, 55).setTo(180);
    v::MetrologyModel model;
    model.setImageSize(im.size());
    int id = model.addLineMeasure({20, 35}, {140, 35}, {.measure_length1 = 10});
    model.apply(im);
    ASSERT_EQ(model.lineResults(id).size(), 1u);
    model.align(v::Transform2D::fromRigid(0, 0, 20));
    EXPECT_TRUE(model.lineResults(id).empty());
    EXPECT_DOUBLE_EQ(model.measureRegions(id).front().center.y, 55.);
    model.apply(im);
    ASSERT_EQ(model.lineResults(id).size(), 1u);
    EXPECT_THROW(model.apply(cv::Mat{}), irt::Exception);
    EXPECT_TRUE(model.lineResults(id).empty());
}

TEST(Inspection, MeasuresInnerBoreWithExplicitLimits)
{
    cv::Mat image(141, 171, CV_8U, cv::Scalar(190));
    cv::circle(image, {85, 70}, 23, cv::Scalar(110), -1);
    cv::circle(image, {85, 70}, 18, cv::Scalar(25), -1);
    v::MetrologyObjectParams options;
    options.num_measures = 48;
    options.measure_length2 = 2;
    options.transition = v::MetrologyTransition::Positive;
    options.select = v::EdgeSelect::First;
    irt::Inspection inspection;
    inspection.add("bore", irt::CircleGauge({85, 70}, 23, options, 0, 2 * CV_PI, std::pair{17., 25.}), {22.5, 23.5});
    auto result = inspection.run(image, true);
    EXPECT_EQ(result.decision, irt::Decision::Reject);
    const auto &reading = std::get<irt::CircleMeasurement>(result["bore"]);
    ASSERT_TRUE(reading.valid());
    EXPECT_NEAR(reading.value->circle.radius, 18, .5);
    EXPECT_EQ(reading.geometry.size(), 48u);
    image.setTo(0);
    EXPECT_EQ(inspection.run(image).decision, irt::Decision::Review);
    EXPECT_TRUE(reading.valid());
}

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

TEST(Metrology, CircleGaugeReportsOutOfBoundsLowContrastAndConcentricRingCounts)
{
    cv::Mat blank(100, 100, CV_8UC1, cv::Scalar(40));

    // Circle extending outside image should report non-zero out_of_bounds_count.
    irt::CircleGauge partial_oob({98, 50}, 20);
    const auto       oob = partial_oob.measure(blank);
    EXPECT_FALSE(oob.valid());
    EXPECT_GT(oob.out_of_bounds_count, 0U);
    EXPECT_EQ(oob.observable_count + oob.out_of_bounds_count, oob.sample_count);

    // Interior circle on flat weak-contrast image reports all calipers observable & low_contrast.
    irt::CircleGauge inside({50, 50}, 20);
    const auto       weak = inside.measure(blank);
    EXPECT_FALSE(weak.valid());
    EXPECT_EQ(weak.out_of_bounds_count, 0U);
    EXPECT_EQ(weak.observable_count, weak.sample_count);
    EXPECT_EQ(weak.low_contrast_count, weak.sample_count);
    EXPECT_EQ(weak.subpixel_failed_count, 0U);

    // Concentric bright/dark ring with First+Positive fits inner edge with zero failure counts.
    cv::Mat ring(120, 120, CV_8UC1, cv::Scalar(20));
    cv::circle(ring, {60, 60}, 35, cv::Scalar(200), -1);
    cv::circle(ring, {60, 60}, 22, cv::Scalar(20), -1);

    v::MetrologyObjectParams p;
    p.transition        = v::MetrologyTransition::Positive;
    p.select            = v::EdgeSelect::First;
    p.measure_threshold = 20.0;
    p.measure_length1   = 25.0;
    irt::CircleGauge concentric({60, 60}, 28, p);
    const auto       hit = concentric.measure(ring);
    ASSERT_TRUE(hit.valid());
    EXPECT_NEAR(hit.value->circle.radius, 22.0, 0.8);
    EXPECT_EQ(hit.out_of_bounds_count, 0U);
    EXPECT_EQ(hit.low_contrast_count, 0U);
    EXPECT_EQ(hit.subpixel_failed_count, 0U);
}
