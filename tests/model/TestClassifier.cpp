#include <gtest/gtest.h>
#include <inferrt/model/Classifier.hpp>
#include <limits>

TEST(Classifier, RanksEachImageAndNormalizesBeforeTruncating)
{
    const float                    logits[]{1000, 1000, 1000, -1000, -1001, -999};
    const std::vector<std::string> labels{"left", "middle", "right"};
    const auto                     rows = irt::decodeClassifications(logits, {2, 3}, 1, labels);
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_EQ(rows[0].size(), 1u);
    ASSERT_EQ(rows[1].size(), 1u);
    EXPECT_EQ(rows[0][0].class_id, 0);
    EXPECT_EQ(rows[0][0].label, "left");
    EXPECT_FLOAT_EQ(rows[0][0].score, 1.f / 3);
    EXPECT_EQ(rows[1][0].label, "right");
    EXPECT_FLOAT_EQ(rows[1][0].logit, -999.f);
    EXPECT_NEAR(rows[1][0].score, .66524096f, 1e-6f);
}

TEST(Classifier, RefusesMalformedAndNonfiniteOutputs)
{
    float data[]{2, 1, -1, 0};
    EXPECT_THROW(irt::decodeClassifications(data, {1, 2, 2}), irt::Exception);
    EXPECT_THROW(irt::decodeClassifications(data, {1, 3}), irt::Exception);
    EXPECT_THROW(irt::decodeClassifications(data, {4, 1}), irt::Exception);
    EXPECT_THROW(irt::decodeClassifications(data, {1, 4}, -1), irt::Exception);
    const auto result = irt::decodeClassifications(data, {2, 2}, 10);
    ASSERT_EQ(result.size(), 2u);
    ASSERT_EQ(result[1].size(), 2u);
    EXPECT_EQ(result[1][0].label, "class_1");
    data[2] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(irt::decodeClassifications(data, {2, 2}), irt::Exception);
}
