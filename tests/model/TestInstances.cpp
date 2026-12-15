#include <gtest/gtest.h>
#include <inferrt/model/InstanceSegmenter.hpp>

#include <limits>

TEST(Instances, NativeYoloUsesTheWinningBranchCellAndBatch)
{
    // Only cell 1 in the stride-16 head survives the score threshold.
    std::vector<float> small(2 * 6 * 16), medium(2 * 6 * 4), large(2 * 6);
    const float        proto[]{1, -1};
    for (int b = 0; b < 2; ++b)
    {
        for (int c = 0; c < 4; ++c) medium[(6 * b + c) * 4 + 1] = .5f;
        medium[(6 * b + 4) * 4 + 1] = 6;
        medium[(6 * b + 5) * 4 + 1] = b ? -1.f : 1.f;
    }
    irt::DetectionTensor outputs[]{
        {"output2",    {2, 6, 1},  large},
        {  "proto", {2, 1, 1, 1},  proto},
        {"output0",   {2, 6, 16},  small},
        {"output1",    {2, 6, 4}, medium}
    };
    const cv::Size sizes[]{
        {32, 32},
        {32, 32}
    };
    irt::DetectionOptions options;
    options.input_size = {32, 32};
    options.min_score  = .9f;
    auto rows          = irt::decodeInstances(outputs, sizes, options);
    ASSERT_EQ(rows.size(), 2u);
    for (const auto &row : rows)
    {
        ASSERT_EQ(row.size(), 1u);
        EXPECT_EQ(cv::countNonZero(row[0].mask), 256);
        EXPECT_EQ(row[0].mask.at<unsigned char>(0, 16), 255);
    }
    outputs[1].shape = {2, 1, 1};
    EXPECT_THROW(irt::decodeInstances(outputs, sizes, options), irt::Exception);
    outputs[1].shape = {2, 1, 1, 1};
    large.back()     = std::numeric_limits<float>::infinity();
    EXPECT_THROW(irt::decodeInstances(outputs, sizes, options), irt::Exception);
}

TEST(Instances, UnpadsYoloAndClipsEvenWithNegativeMaskThreshold)
{
    // Centered 8x4 image inside 8x8. Padding logits are negative.
    const float          data[]{4, 4, 4, 4, .9f, 1};
    const float          proto[]{-5, -5, 1, 1, 1, 1, -5, -5};
    irt::DetectionTensor outputs[]{
        {"output1", {1, 1, 8, 1}, proto},
        {"output0",    {1, 6, 1},  data}
    };
    const cv::Size sizes[]{
        {8, 4}
    };
    irt::DetectionOptions options;
    options.input_size = {8, 8};
    options.classes    = 1;
    const auto rows    = irt::decodeInstances(outputs, sizes, options, -.1f);
    ASSERT_EQ(rows[0].size(), 1u);
    const auto &hit = rows[0][0];
    EXPECT_FLOAT_EQ(hit.box.x, 2.f);
    EXPECT_FLOAT_EQ(hit.score, .9f);
    EXPECT_EQ(cv::countNonZero(hit.mask), 16);
    EXPECT_EQ(hit.mask.at<unsigned char>(0, 2), 255);
    EXPECT_EQ(hit.mask.at<unsigned char>(3, 6), 0);
    outputs[0].shape = {1, 2, 4, 1};
    EXPECT_THROW(irt::decodeInstances(outputs, sizes, options), irt::Exception);
}

TEST(Instances, PreservesQueryAndImageAfterRanking)
{
    const float                boxes[]{.5f, .5f, .8f, .8f, .5f, .5f, .8f, .8f, .5f, .5f, .8f, .8f, .5f, .5f, .8f, .8f};
    const float                labels[]{2, -4, 5, 4, -2, 5, -5, -5};
    float                      masks[]{-1, -1, 1, -1, -1, 1, 1, 1};
    const irt::DetectionTensor outputs[]{
        {"labels",    {2, 2, 2}, labels},
        { "masks", {2, 2, 1, 2},  masks},
        {  "dets",    {2, 2, 4},  boxes}
    };
    const cv::Size sizes[]{
        {6, 4},
        {4, 8}
    };
    irt::DetectionOptions options;
    options.labels  = {"left", "right"};
    const auto rows = irt::decodeInstances(outputs, sizes, options);
    masks[2]        = -1;
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_EQ(rows[0].size(), 1u);
    ASSERT_EQ(rows[1].size(), 1u);
    EXPECT_EQ(rows[0][0].label, "left");
    EXPECT_EQ(rows[1][0].label, "right");
    for (int b = 0; b < 2; ++b)
    {
        const auto &mask = rows[b][0].mask;
        ASSERT_EQ(mask.type(), CV_8UC1);
        ASSERT_EQ(mask.size(), sizes[b]);
        EXPECT_EQ(mask.at<unsigned char>(1, 0), b ? 0 : 255);
        EXPECT_EQ(mask.at<unsigned char>(1, mask.cols - 1), b ? 255 : 0);
    }
}

TEST(Instances, YoloMaskRoundsAndClampsFractionalOutOfBoundsBox)
{
    const float          data[]{4.2f, 4.2f, 8.0f, 4.0f, 0.9f, 1.0f};
    const float          protos[]{2.0f};
    irt::DetectionTensor outputs[]{
        {"output1", {1, 1, 1, 1}, protos},
        {"output0",    {1, 6, 1},   data}
    };
    const cv::Size sizes[]{
        {8, 4}
    };
    irt::DetectionOptions options;
    options.input_size = {8, 8};
    options.classes    = 1;

    const auto rows = irt::decodeInstances(outputs, sizes, options, 0.0f);
    ASSERT_EQ(rows.size(), 1u);
    ASSERT_EQ(rows[0].size(), 1u);
    const auto &mask = rows[0][0].mask;
    ASSERT_EQ(mask.size(), cv::Size(8, 4));
    EXPECT_EQ(mask.at<unsigned char>(0, 0), 255);
    EXPECT_EQ(mask.at<unsigned char>(3, 7), 255);
}
