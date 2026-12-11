#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <opencv2/core.hpp>

#include <cstdlib>
#include <fstream>
#include <random>
using namespace irt::features;

TEST(RoiPatchLibraryTest, BatchesPreserveIdentityAndClusterIdenticalCrops)
{
    const char *engine = std::getenv("INFERRT_ROI_PATCH_ENGINE");
    if (!engine)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_ENGINE to a CLS+patch TensorRT engine";

    {
        RoiPatchLibrary bank(engine);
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
        auto file = std::filesystem::temp_directory_path()
                  / ("inferrt_patch_roundtrip_" + std::to_string(std::random_device{}()) + ".test");
        bank.saveIndex(file);
        bank.saveIndex(file);
        auto ranks = bank.search(image, items, 50);
        EXPECT_EQ(ranks[0].size(), 6u);
        EXPECT_EQ(ranks[0][0].roi_id, 20);
        EXPECT_EQ(ranks[0][1].roi_id, 21);
        EXPECT_THROW(bank.search(image, items, 51), irt::Exception);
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
        RoiPatchConfig cpu;
        cpu.preprocess_backend = irt::PreprocessBackend::CPU;
        RoiPatchLibrary loaded(engine, cpu);
        loaded.loadIndex(file);
        auto after = loaded.search(image, items, 50);
        for (size_t i = 0; i < ranks.size(); ++i)
            for (size_t j = 0; j < 6; ++j)
            {
                EXPECT_EQ(ranks[i][j].roi_id, after[i][j].roi_id);
                EXPECT_EQ(ranks[i][j].score, after[i][j].score);
            }
        auto res = loaded.cluster(c);
        EXPECT_EQ(result.labels, res.labels);
        EXPECT_EQ(result.probabilities, res.probabilities);
        std::vector<RoiFeatureItem> many(51, items[0]);
        auto                        multi = loaded.search(image, many, 3);
        EXPECT_EQ(multi.size(), 51u);
        EXPECT_EQ(multi.front()[0].roi_id, multi.back()[0].roi_id);
        {
            std::fstream stream(file, std::ios::binary | std::ios::in | std::ios::out);
            stream.seekg(8);
            char b;
            stream.get(b);
            stream.seekp(8);
            stream.put(char(b ^ 1));
        }
        EXPECT_THROW(loaded.loadIndex(file), irt::Exception);
        bank.saveIndex(file);
        {
            std::fstream stream(file, std::ios::binary | std::ios::in | std::ios::out);
            stream.seekg(-1, std::ios::end);
            char b;
            stream.get(b);
            stream.seekp(-1, std::ios::end);
            stream.put(char(b ^ 1));
        }
        EXPECT_THROW(loaded.loadIndex(file), irt::Exception);
        std::filesystem::resize_file(file, 12);
        EXPECT_THROW(loaded.loadIndex(file), irt::Exception);
        EXPECT_EQ(loaded.search(image, {items[0]})[0][0].roi_id, 20);
        std::filesystem::remove(file);
        EXPECT_THROW(bank.append(image, {items.front()}), irt::Exception);
    }
}

TEST(RoiPatchLibraryTest, SelectsAcrossGalleryTilesAfterGrowth)
{
    const char *engine = std::getenv("INFERRT_ROI_PATCH_ENGINE");
    if (!engine)
        GTEST_SKIP();
    RoiPatchLibrary bank(engine);
    cv::Mat         image(64, 128, CV_8UC3);
    cv::RNG         rng(13);
    rng.fill(image, cv::RNG::UNIFORM, 0, 255);
    image(cv::Rect(64, 0, 64, 64)).setTo(cv::Scalar(255, 0, 0));
    std::vector<RoiFeatureItem> copies(4100);
    for (size_t i = 0; i < copies.size(); ++i)
    {
        copies[i].roi_id = int64_t(10000 - i);
        copies[i].roi    = {0, 0, 64, 64};
    }
    bank.append(image, copies);
    RoiFeatureItem last{
        1,
        {},
        {64, 0, 128, 64},
        {}
    };
    bank.append(image, {last});
    auto rows = bank.search(image, {copies.front(), last}, 50);
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_EQ(rows[0].size(), 50u);
    EXPECT_EQ(rows[1][0].roi_id, 1);
    for (int j = 0; j < 50; ++j) EXPECT_EQ(rows[0][j].roi_id, copies[j].roi_id);
}

TEST(RoiPatchLibraryTest, RejectsInvalidWeightsConfig)
{
    const auto temp = std::filesystem::temp_directory_path() / "inferrt_patch_invalid_cfg.wts";
    {
        std::ofstream out(temp);
        out << "0\n";
    }

    RoiPatchConfig bad_model;
    bad_model.model_name = "not_a_model";
    EXPECT_THROW(RoiPatchLibrary(temp, bad_model), irt::Exception);

    RoiPatchConfig bad_size;
    bad_size.input_size = 0;
    EXPECT_THROW(RoiPatchLibrary(temp, bad_size), irt::Exception);

    RoiPatchConfig bad_batch;
    bad_batch.max_batch = 51;
    EXPECT_THROW(RoiPatchLibrary(temp, bad_batch), irt::Exception);

    std::filesystem::remove(temp);
    EXPECT_THROW(RoiPatchLibrary(temp, RoiPatchConfig{}), irt::Exception);
}

TEST(RoiPatchLibraryTest, BuildsAndCachesEngineFromWeightsFile)
{
    const char *weights = std::getenv("INFERRT_ROI_PATCH_WEIGHTS");
    if (!weights)
        weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_WEIGHTS or ROI_DINO_WEIGHTS to DINOv3 weights (.wts/.safetensors/.pt)";

    const std::filesystem::path src(weights);
    if (!std::filesystem::is_regular_file(src))
        GTEST_SKIP() << "Weights file not found: " << src;

    const auto temp_dir = std::filesystem::temp_directory_path()
                        / ("inferrt_patch_weights_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(temp_dir);
    const auto local_weights = temp_dir / ("dinov3_patch_test" + src.extension().string());
    std::error_code ec;
    std::filesystem::create_hard_link(src, local_weights, ec);
    if (ec)
        std::filesystem::copy_file(src, local_weights, std::filesystem::copy_options::overwrite_existing);

    RoiPatchConfig cfg;
    cfg.input_size = 80;
    cfg.max_batch  = 16;
    cfg.cache_dir  = temp_dir / "cache";

    cv::Mat image(64, 128, CV_8UC1);
    cv::RNG rng(42);
    rng.fill(image, cv::RNG::UNIFORM, 0, 255);
    image(cv::Rect(64, 0, 64, 64)).setTo(cv::Scalar(240));
    std::vector<RoiFeatureItem> items;
    for (int i = 0; i < 6; ++i)
    {
        float x = i < 3 ? 0.f : 64.f;
        items.push_back({10 + i, {}, {x, 0, x + 64, 64}, {}});
    }

    const auto index_file = temp_dir / "gallery.index";
    std::vector<std::vector<RoiPatchHit>> first_ranks;
    {
        RoiPatchLibrary bank(local_weights, cfg);
        bank.append(image, items);
        bank.saveIndex(index_file);
        first_ranks = bank.search(image, items, 3);
        EXPECT_EQ(first_ranks[0][0].roi_id, 10);
        EXPECT_EQ(first_ranks[4][0].roi_id, 13);
    }

    size_t engine_count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(cfg.cache_dir))
    {
        if (entry.path().extension() == ".engine")
            ++engine_count;
    }
    EXPECT_EQ(engine_count, 1U);

    {
        RoiPatchLibrary cached(local_weights, cfg);
        cached.loadIndex(index_file);
        const auto second_ranks = cached.search(image, items, 3);
        ASSERT_EQ(first_ranks.size(), second_ranks.size());
        for (size_t i = 0; i < first_ranks.size(); ++i)
        {
            ASSERT_EQ(first_ranks[i].size(), second_ranks[i].size());
            for (size_t j = 0; j < first_ranks[i].size(); ++j)
            {
                EXPECT_EQ(first_ranks[i][j].roi_id, second_ranks[i][j].roi_id);
                EXPECT_NEAR(first_ranks[i][j].score, second_ranks[i][j].score, 1e-6f);
            }
        }
        irt::ops::HDBSCANConfig hc;
        hc.min_cluster_size = hc.min_samples = 2;
        const auto cl = cached.cluster(hc);
        ASSERT_EQ(cl.labels.size(), 6U);
        EXPECT_EQ(cl.labels[0], cl.labels[2]);
        EXPECT_EQ(cl.labels[3], cl.labels[5]);
        EXPECT_NE(cl.labels[0], cl.labels[3]);
    }

    std::filesystem::remove_all(temp_dir, ec);
}
