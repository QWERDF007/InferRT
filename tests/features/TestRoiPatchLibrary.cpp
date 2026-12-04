#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <opencv2/core.hpp>

#include <cstdlib>
using namespace irt::features;

TEST(RoiPatchLibraryTest, BatchesPreserveIdentityAndClusterIdenticalCrops)
{
    const char *engine = std::getenv("INFERRT_ROI_PATCH_ENGINE");
    if (!engine)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_ENGINE to a CLS+patch TensorRT engine";
    for (auto storage : {PatchStorage::Float16, PatchStorage::E4M3})
    {
        RoiPatchConfig cfg;
        cfg.batch   = 3;
        cfg.storage = storage;
        RoiPatchLibrary bank(engine, 6, cfg);
        cv::Mat         image(64, 128, CV_8UC3);
        cv::RNG         rng(12);
        rng.fill(image, cv::RNG::UNIFORM, 0, 255);
        image(cv::Rect(64, 0, 64, 64)).setTo(cv::Scalar(255, 0, 0));
        std::vector<RoiFeatureItem> items;
        for (int i = 0; i < 6; ++i)
        {
            float x = i < 3 ? 0.f : 64.f;
            items.push_back({
                20 + i,
                {},
                {x, 0, x + 64, 64},
                {}
            });
        }
        bank.append(image, items);
        auto matches = bank.search(image, {items[4], items[0]}, 2);
        ASSERT_EQ(matches.size(), 2u);
        EXPECT_GE(matches[0].at(0).roi_id, 23);
        EXPECT_LT(matches[1].at(0).roi_id, 23);
        irt::ops::HDBSCANConfig c;
        c.min_cluster_size = c.min_samples = 2;
        auto result                        = bank.cluster(c);
        ASSERT_EQ(result.labels.size(), 6u);
        EXPECT_GE(result.labels[0], 0);
        EXPECT_GE(result.labels[3], 0);
        EXPECT_EQ(result.labels[0], result.labels[2]);
        EXPECT_EQ(result.labels[3], result.labels[5]);
        EXPECT_NE(result.labels[0], result.labels[3]);
        EXPECT_THROW(bank.append(image, {items.front()}), irt::Exception);
    }
}
