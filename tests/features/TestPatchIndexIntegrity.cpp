#include "patch/PatchIndex.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>

TEST(PatchIndexTest, RoundtripsStretchLetterboxAndCropFp8WithCalibration)
{
    using irt::features::patch::PatchIndex;

    auto make_path = [](const char *tag)
    {
        return std::filesystem::path(testing::TempDir())
             / ("roi-idx2-" + std::string(tag) + "-" + std::to_string(std::random_device{}()));
    };

    // Case 1: Stretch FP16 (no area, no calibration)
    {
        PatchIndex written;
        written.engine       = 13;
        written.stride       = 128;
        written.method       = 0;
        written.flags        = 0;
        written.shape_weight = 0.0f;
        written.resize(5, false, false, 0);
        for (size_t i = 0; i < written.ids.size(); ++i)
            written.ids[i] = static_cast<int64_t>(100 + i);
        written.cls[7]   = 42;
        written.patch[9] = 17;
        written.valid[2] = 1;

        const auto path = make_path("stretch-fp16");
        written.save(path);

        PatchIndex loaded;
        loaded.engine       = 13;
        loaded.stride       = 128;
        loaded.method       = 0;
        loaded.flags        = 0;
        loaded.shape_weight = 0.0f;
        loaded.read(path);
        EXPECT_EQ(loaded.ids, written.ids);
        EXPECT_EQ(loaded.cls, written.cls);
        EXPECT_EQ(loaded.patch, written.patch);
        EXPECT_EQ(loaded.valid, written.valid);
        EXPECT_TRUE(loaded.area.empty());
        EXPECT_TRUE(loaded.calibration_peaks.empty());
        std::filesystem::remove(path);
    }

    // Case 2: Letterbox FP16 (with 16B area + shape_weight=0.25)
    {
        PatchIndex written;
        written.engine       = 29;
        written.stride       = 384;
        written.method       = 1;
        written.flags        = PatchIndex::kFlagHasArea;
        written.shape_weight = 0.25f;
        written.resize(4, false, true, 0);
        written.ids     = {10, 20, 30, 40};
        written.area[5] = 200;

        const auto path = make_path("letterbox-fp16");
        written.save(path);

        PatchIndex loaded;
        loaded.engine       = 29;
        loaded.stride       = 384;
        loaded.method       = 1;
        loaded.flags        = PatchIndex::kFlagHasArea;
        loaded.shape_weight = 0.25f;
        loaded.read(path);
        EXPECT_EQ(loaded.ids, written.ids);
        EXPECT_EQ(loaded.area, written.area);
        EXPECT_FLOAT_EQ(loaded.shape_weight, 0.25f);
        std::filesystem::remove(path);
    }

    // Case 3: Crop FP8 (1B/elem + 16B area + 48 calibration floats)
    {
        PatchIndex written;
        written.engine       = 77;
        written.stride       = 384;
        written.method       = 2;
        written.flags        = PatchIndex::kFlagFp8 | PatchIndex::kFlagHasArea;
        written.shape_weight = 0.25f;
        written.resize(3, true, true, 48);
        written.ids       = {1, 2, 3};
        written.cls[3]    = 19;
        written.area[15]  = 128;
        for (size_t i = 0; i < 48; ++i)
            written.calibration_peaks[i] = 1.5f + static_cast<float>(i) * 0.25f;

        const auto path = make_path("crop-fp8");
        written.save(path);

        PatchIndex loaded;
        loaded.engine       = 77;
        loaded.stride       = 384;
        loaded.method       = 2;
        loaded.flags        = PatchIndex::kFlagFp8 | PatchIndex::kFlagHasArea;
        loaded.shape_weight = 0.25f;
        loaded.read(path);
        EXPECT_EQ(loaded.ids, written.ids);
        EXPECT_EQ(loaded.cls, written.cls);
        EXPECT_EQ(loaded.area, written.area);
        EXPECT_EQ(loaded.calibration_peaks, written.calibration_peaks);
        std::filesystem::remove(path);
    }
}

TEST(PatchIndexTest, RejectsInteriorPayloadMutationAndMetadataMismatchWithoutReplacingLoadedRows)
{
    using irt::features::patch::PatchIndex;
    PatchIndex written;
    written.engine       = 13;
    written.stride       = 128;
    written.method       = 1;
    written.flags        = PatchIndex::kFlagHasArea;
    written.shape_weight = 0.25f;
    written.resize(33, false, true, 0);
    written.ids[0] = 74;
    auto path = std::filesystem::path(testing::TempDir()) / ("roi-checksum-" + std::to_string(std::random_device{}()));
    written.save(path);

    PatchIndex loaded;
    loaded.engine       = 13;
    loaded.stride       = 128;
    loaded.method       = 1;
    loaded.flags        = PatchIndex::kFlagHasArea;
    loaded.shape_weight = 0.25f;
    loaded.read(path);
    ASSERT_EQ(loaded.ids, written.ids);

    // Metadata mismatches must reject without mutating loaded rows.
    loaded.ids.front() = 19;
    {
        PatchIndex bad = loaded;
        bad.method     = 0;
        EXPECT_THROW(bad.read(path), irt::Exception);
        EXPECT_EQ(bad.ids.front(), 19);
    }
    {
        PatchIndex bad = loaded;
        bad.flags      = 0;
        EXPECT_THROW(bad.read(path), irt::Exception);
        EXPECT_EQ(bad.ids.front(), 19);
    }
    {
        PatchIndex bad   = loaded;
        bad.shape_weight = 0.0f;
        EXPECT_THROW(bad.read(path), irt::Exception);
        EXPECT_EQ(bad.ids.front(), 19);
    }

    // Interior byte mutation must fail checksum verification without replacing rows.
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(67001);
    file.put('x');
    file.close();
    EXPECT_THROW(loaded.read(path), irt::Exception);
    EXPECT_EQ(loaded.ids.front(), 19);
    std::filesystem::remove(path);
}
