#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/Detector.hpp>

#include <limits>

TEST(Detector, PreservesLastPixelOfHalfOpenBox)
{
    const float data[]{31.5f, 23.5f, 1, 1, .99f};
    const irt::DetectionTensor tensor{"output", {1, 5, 1}, data};
    const cv::Size size{32, 24};
    irt::DetectionOptions options;
    options.input_size = size;
    options.classes = 1;
    auto rows = irt::decodeDetections({&tensor, 1}, {&size, 1}, options);
    ASSERT_EQ(rows.at(0).size(), 1U);
    EXPECT_EQ(rows[0][0].box, cv::Rect2f(31, 23, 1, 1));
}

TEST(Detector, KeepsImagesSeparateAndBindsRFDetrByName)
{
    const float                boxes[]{.5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f};
    const float                logits[]{3.f, -2.f, 2.f, -2.f};
    const irt::DetectionTensor outputs[]{
        {"labels", {2, 1, 2}, logits},
        {  "dets", {2, 1, 4},  boxes}
    };
    const cv::Size sizes[]{
        { 80, 40},
        {160, 80}
    };
    const auto hits = irt::decodeDetections(outputs, sizes, {.max_detections = 1});
    ASSERT_EQ(hits.size(), 2u);
    ASSERT_EQ(hits[0].size(), 1u);
    ASSERT_EQ(hits[1].size(), 1u);
    EXPECT_FLOAT_EQ(hits[0][0].box.x, 20.f);
    EXPECT_FLOAT_EQ(hits[1][0].box.x, 40.f);
    EXPECT_FLOAT_EQ(hits[1][0].box.br().y, 60.f);
    EXPECT_GT(hits[0][0].score, hits[1][0].score);
}

TEST(Detector, MapsOfficialCocoIdsWithoutShiftingOrFillingHoles)
{
    std::vector<std::string> labels(80, "object");
    labels.front()   = "person";
    labels.back()    = "toothbrush";
    const auto by_id = irt::detectionLabels(labels, true);
    ASSERT_EQ(by_id.size(), 91u);
    EXPECT_EQ(by_id[0], "class_0");
    EXPECT_EQ(by_id[1], "person");
    EXPECT_EQ(by_id[90], "toothbrush");
    EXPECT_EQ(irt::detectionLabels(labels, false), labels);

    labels[5] = "bus";
    float scores[91]{};
    scores[6] = 5;
    const float                boxes[]{.5f, .5f, .5f, .5f};
    const irt::DetectionTensor outputs[]{
        {"labels", {1, 1, 91}, scores},
        {  "dets",  {1, 1, 4},  boxes}
    };
    const cv::Size sizes[]{
        {80, 40}
    };
    const auto hits = irt::decodeDetections(outputs, sizes, {.min_score = .8f, .labels = labels});
    ASSERT_EQ(hits[0].size(), 1u);
    EXPECT_EQ(hits[0][0].class_id, 6);
    EXPECT_EQ(hits[0][0].label, "bus");
}

TEST(Detector, LegacyYoloUsesAnchorAndObjectness)
{
    std::vector<float> large(18 * 16, -20), middle(18 * 4, -20), small(18, -20);
    for (int channel = 0; channel < 6; ++channel) large[16 * channel + 5] = 0;
    irt::DetectionTensor outputs[]{
        {"output0", {1, 18, 4, 4},  large},
        {"output1", {1, 18, 2, 2}, middle},
        {"output2", {1, 18, 1, 1},  small}
    };
    const cv::Size sizes[]{
        {32, 32}
    };
    irt::DetectionOptions options;
    options.input_size = sizes[0];
    const auto hits    = irt::decodeDetections(outputs, sizes, options);
    ASSERT_EQ(hits.at(0).size(), 1u);
    EXPECT_FLOAT_EQ(hits[0][0].box.x, 7.f);
    EXPECT_FLOAT_EQ(hits[0][0].box.br().y, 18.5f);
    EXPECT_FLOAT_EQ(hits[0][0].score, .25f);
    options.anchors[0][0] = 0;
    EXPECT_THROW(irt::decodeDetections(outputs, sizes, options), irt::Exception);
}

TEST(Detector, FlatYoloUsesProbabilitiesAndClassAwareSuppression)
{
    float                values[]{16, 16, 16, 16, 16, 16, 8, 8, 8, 4, 4, 4, .9f, .8f, .01f, .1f, .1f, .9f};
    irt::DetectionTensor out{
        "output0",
        {1, 6, 3},
        values
    };
    const cv::Size        image{64, 32};
    irt::DetectionOptions options;
    options.input_size = {32, 32};
    options.labels     = {"bolt", "nut"};
    const auto hits    = irt::decodeDetections({&out, 1}, {&image, 1}, options);
    ASSERT_EQ(hits.at(0).size(), 2u);
    EXPECT_EQ(hits[0][0].label, "bolt");
    EXPECT_EQ(hits[0][1].label, "nut");
    EXPECT_FLOAT_EQ(hits[0][0].box.x, 24);
    EXPECT_FLOAT_EQ(hits[0][0].box.y, 12);
    EXPECT_FLOAT_EQ(hits[0][0].score, .9f);
    out.name = "output";
    const auto single = irt::decodeDetections({&out, 1}, {&image, 1}, options);
    ASSERT_EQ(single.at(0).size(), 2u);
    EXPECT_EQ(single[0][0].label, "bolt");
    values[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(irt::decodeDetections({&out, 1}, {&image, 1}, options), irt::Exception);
    out.values = out.values.first(17);
    EXPECT_THROW(irt::decodeDetections({&out, 1}, {&image, 1}, options), irt::Exception);
}

TEST(Detector, OrdersNativeYoloHeadsAndValidatesEachGrid)
{
    std::vector<float> small(5, -20), middle(5 * 4, -20), large(5 * 16, -20);
    for (int i = 0; i < 4; ++i) large[16 * i + 5] = .5f;
    large[16 * 4 + 5] = 10;
    irt::DetectionTensor outputs[]{
        {"output2",  {1, 5, 1},  small},
        {"output0", {1, 5, 16},  large},
        {"output1",  {1, 5, 4}, middle}
    };
    const cv::Size        image{32, 32};
    irt::DetectionOptions options;
    options.input_size = image;
    auto hits          = irt::decodeDetections(outputs, {&image, 1}, options);
    ASSERT_EQ(hits[0].size(), 1u);
    EXPECT_FLOAT_EQ(hits[0][0].box.x, 8);
    EXPECT_FLOAT_EQ(hits[0][0].box.br().y, 16);
    std::swap(outputs[0].name, outputs[1].name);
    EXPECT_THROW(irt::decodeDetections(outputs, {&image, 1}, options), irt::Exception);
}
