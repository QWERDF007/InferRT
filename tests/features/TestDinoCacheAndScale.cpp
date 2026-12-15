#include <gtest/gtest.h>

#include <inferrt/core/Exception.hpp>

#include "dino/DinoFeatureCache.hpp"
#include "dino/DinoIndexStore.hpp"
#include "dino/DinoIngest.hpp"

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using irt::features::priv::DinoCanonicalImage;
using irt::features::priv::DinoFeatureGrid;
using irt::features::priv::DinoFeatureGridCache;
using irt::features::priv::DinoImageCache;
using irt::features::priv::DinoImageIdentity;
using irt::features::priv::DinoIndexContract;
using irt::features::priv::DinoIndexReader;
using irt::features::priv::DinoIndexWriter;
using irt::features::priv::DinoRegionDescriptor;
using irt::features::priv::DinoViewPlan;

std::shared_ptr<DinoFeatureGrid> makeDummyGrid(size_t floats)
{
    auto grid = std::make_shared<DinoFeatureGrid>();
    grid->channels = 4;
    grid->tokens.assign(floats, 1.0F);
    grid->tokens.shrink_to_fit();
    grid->valid_area.shrink_to_fit();
    return grid;
}

TEST(DinoByteLruCacheTest, FeatureAndImageCachesEnforceBudgetAndSurviveEviction)
{
    // Each grid of 8 floats occupies >= 32 bytes. Budget = 64 bytes -> holds 2 grids of 8 floats.
    DinoFeatureGridCache feature_cache(64U);
    auto g1 = makeDummyGrid(8U);
    auto g2 = makeDummyGrid(8U);
    auto g3 = makeDummyGrid(8U);
    auto g_huge = makeDummyGrid(64U);

    feature_cache.insert("k_huge", g_huge);
    EXPECT_EQ(feature_cache.bytes(), 0U);
    EXPECT_EQ(feature_cache.find("k_huge"), nullptr);
    EXPECT_EQ(feature_cache.misses(), 1U);

    feature_cache.insert("k1", g1);
    feature_cache.insert("k2", g2);
    EXPECT_EQ(feature_cache.bytes(), 64U);

    // Promote k1 to MRU via find().
    auto hit1 = feature_cache.find("k1");
    ASSERT_NE(hit1, nullptr);
    EXPECT_EQ(feature_cache.hits(), 1U);

    // Inserting k3 should evict k2 (not k1).
    feature_cache.insert("k3", g3);
    EXPECT_EQ(feature_cache.find("k2"), nullptr);
    EXPECT_NE(feature_cache.find("k1"), nullptr);
    EXPECT_NE(feature_cache.find("k3"), nullptr);
    EXPECT_EQ(feature_cache.bytes(), 64U);

    // Overwriting k1 with smaller grid (4 floats = 16 bytes) updates byte total accurately.
    feature_cache.insert("k1", makeDummyGrid(4U));
    EXPECT_EQ(feature_cache.bytes(), 48U);

    // Surviving shared_ptr to evicted g2 remains valid across concurrent lookups/evictions.
    std::atomic<bool> stop{false};
    std::thread reader([&]() {
        while (!stop.load(std::memory_order_relaxed))
        {
            auto ptr = feature_cache.find("k1");
            if (ptr)
            {
                EXPECT_FALSE(ptr->tokens.empty());
            }
        }
    });
    for (int i = 0; i < 100; ++i)
    {
        feature_cache.insert("churn_" + std::to_string(i), makeDummyGrid(8U));
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    EXPECT_LE(feature_cache.bytes(), 64U);
    EXPECT_EQ(g2->tokens.size(), 8U);

    // Verify DinoImageCache shares identical byte-budget eviction semantics.
    DinoImageCache image_cache(300U); // Two 10x10 CV_8UC3 (300 bytes total = too big for two 6x10? 10*10*3 = 300)
    auto make_img = [](int rows, int cols) {
        auto img = std::make_shared<DinoCanonicalImage>();
        img->image = cv::Mat(rows, cols, CV_8UC3, cv::Scalar(1, 2, 3));
        return img;
    };
    image_cache.insert("too_big", make_img(10, 11)); // 330 bytes > 300
    EXPECT_EQ(image_cache.bytes(), 0U);
    image_cache.insert("a", make_img(5, 10)); // 150 bytes
    image_cache.insert("b", make_img(5, 10)); // 150 bytes -> total 300
    EXPECT_EQ(image_cache.bytes(), 300U);
    ASSERT_NE(image_cache.find("a"), nullptr);
    image_cache.insert("c", make_img(5, 10)); // evicts "b"
    EXPECT_EQ(image_cache.find("b"), nullptr);
    EXPECT_NE(image_cache.find("a"), nullptr);
    EXPECT_EQ(image_cache.bytes(), 300U);
}

TEST(DinoIndexScaleTest, UniqueImageIdsAndEmptyViewCursorMatchBinarySearch)
{
    const fs::path root = fs::temp_directory_path() / "inferrt_dino_cache_scale_test";
    fs::remove_all(root);
    fs::create_directories(root);

    DinoIndexContract contract;
    contract.coarse_dimension = 4;
    contract.quantize_int8 = false;

    const fs::path index_dir = root / "index";
    DinoViewPlan plan;
    plan.input_width = 64;
    plan.input_height = 64;
    plan.patch_size = 16;
    plan.grid_height = 4;
    plan.grid_width = 4;
    plan.is_full_view = true;

    constexpr int kNumImages = 2000;
    {
        DinoIndexWriter writer(index_dir, contract);
        for (int i = 0; i < kNumImages; ++i)
        {
            DinoImageIdentity img;
            img.image_id = static_cast<int64_t>(10000 + i * 3);
            img.width = 64;
            img.height = 64;
            writer.addImage(img);
        }

        DinoImageIdentity dup;
        dup.image_id = 10000 + 333 * 3;
        dup.width = 64;
        dup.height = 64;
        EXPECT_THROW(writer.addImage(dup), irt::Exception);

        // Give every image a view; only selected views have region descriptors
        // (consecutive empty views at start, middle, and tail: [0, 1, 0, 0, 5, 0, ...]).
        const int counts[] = {0, 1, 0, 0, 5, 0};
        for (int i = 0; i < kNumImages; ++i)
        {
            const int view_id = writer.addView(i, plan);
            const int r_count = (i < 6) ? counts[i] : (i % 97 == 0 ? 2 : 0);
            for (int r = 0; r < r_count; ++r)
            {
                DinoRegionDescriptor desc;
                desc.grid_row = 0;
                desc.grid_col = 0;
                desc.grid_height = 1;
                desc.grid_width = 1;
                desc.valid_fraction = 1.0F;
                writer.addRegion(view_id, desc, {1.0F, 0.0F, 0.0F, 0.0F});
            }
        }
        (void)writer.finish();
    }

    {
        DinoIndexReader reader(index_dir);
        for (int i = 0; i < kNumImages; ++i)
        {
            EXPECT_EQ(reader.imageIndexById(static_cast<int64_t>(10000 + i * 3)), i);
        }
        EXPECT_EQ(reader.imageIndexById(-999), -1);
        EXPECT_EQ(reader.imageIndexById(10001), -1);

        // Compare monotonic cursor walk against binary-search viewOfRegionDescriptor
        const auto &offsets = reader.offsets();
        const size_t view_count = reader.views().size();
        size_t cursor = 0;
        for (size_t desc_idx = 0; desc_idx < reader.regionCount(); ++desc_idx)
        {
            while (cursor + 1U < view_count && static_cast<int64_t>(desc_idx) >= offsets[cursor + 1U])
            {
                ++cursor;
            }
            EXPECT_EQ(static_cast<int>(cursor), reader.viewOfRegionDescriptor(desc_idx)) << "desc=" << desc_idx;
        }
    }

    fs::remove_all(root);
}

} // namespace
