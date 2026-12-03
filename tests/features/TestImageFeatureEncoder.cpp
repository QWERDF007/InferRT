#include <gtest/gtest.h>
#include <inferrt/features/ImageFeatureEncoder.hpp>

#include <algorithm>
#include <cstdlib>

TEST(ImageFeatureEncoderTest, IndexedBatchFollowsRequestedImageOrder)
{
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights) GTEST_SKIP() << "Set ROI_DINO_WEIGHTS to the DINOv3 S16 weights";
    const auto images = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const std::vector<std::filesystem::path> paths{images / "bus.jpg", images / "dog.jpg"};
    irt::features::FeatureExtractionConfig config;
    config.model_name = "dinov3_vits16";
    config.feature_name = "x_norm_clstoken";
    config.model_batch_size = 2;
    irt::features::ImageFeatureEncoder encoder(config, weights);
    const auto ordered = encoder.extractBatch(paths, 0, 2);
    const auto reverse = encoder.extractBatch(paths, std::vector<size_t>{1, 0});
    const auto width = static_cast<size_t>(encoder.featureDim());
    ASSERT_EQ(width, 384U);
    ASSERT_EQ(ordered.size(), width * 2);
    ASSERT_EQ(reverse.size(), ordered.size());
    for (size_t i = 0; i < width; ++i)
    {
        EXPECT_NEAR(reverse[i], ordered[width + i], 0.0003f);
        EXPECT_NEAR(reverse[width + i], ordered[i], 0.0003f);
    }
    EXPECT_FALSE(std::equal(ordered.begin(), ordered.begin() + width, ordered.begin() + width));
}
