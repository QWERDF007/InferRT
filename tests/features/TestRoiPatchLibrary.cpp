#include "patch/Crop.cuh"
#include "patch/HalfEncoder.cuh"
#include "patch/PatchBuffers.hpp"
#include "patch/PatchIndex.hpp"
#include "patch/StageFrame.hpp"

#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/FeatureConfig.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <inferrt/features/SAMImagePredictor.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>

using namespace irt::features;

namespace {

const char *resolvePatchWeightsEnv()
{
    if (const char *weights = std::getenv("INFERRT_ROI_PATCH_WEIGHTS"))
        return weights;
    return std::getenv("ROI_DINO_WEIGHTS");
}

std::filesystem::path makeTempDir(const char *prefix)
{
    auto dir = std::filesystem::temp_directory_path()
             / (std::string(prefix) + "_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    return dir;
}

std::filesystem::path linkOrCopyFile(const std::filesystem::path &src, const std::filesystem::path &dst)
{
    std::error_code ec;
    std::filesystem::create_hard_link(src, dst, ec);
    if (ec)
        std::filesystem::copy_file(src, dst, std::filesystem::copy_options::overwrite_existing);
    return dst;
}

} // namespace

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
    // Keep the last four copies in the same execution bucket as the first 4096.
    // Identical pixels alone do not guarantee a tie across different TensorRT GEMMs.
    RoiPatchConfig config;
    config.max_batch = 8;
    RoiPatchLibrary bank(engine, config);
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
    for (int j = 0; j < 50; ++j)
    {
        EXPECT_EQ(rows[0][j].score, rows[0][0].score);
        EXPECT_EQ(rows[0][j].roi_id, copies[j].roi_id);
    }
}

TEST(RoiPatchLibraryTest, RejectsInvalidWeightsConfigAndUnsupportedFp8Consumers)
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

    RoiPatchConfig bad_method;
    bad_method.method = static_cast<RoiPatchMethod>(99);
    EXPECT_THROW(RoiPatchLibrary(temp, bad_method), irt::Exception);

    RoiPatchConfig bad_weight_hi;
    bad_weight_hi.shape_weight = 1.25f;
    EXPECT_THROW(RoiPatchLibrary(temp, bad_weight_hi), irt::Exception);

    RoiPatchConfig bad_weight_neg;
    bad_weight_neg.shape_weight = -0.2f;
    EXPECT_THROW(RoiPatchLibrary(temp, bad_weight_neg), irt::Exception);

    RoiPatchConfig bad_weight_nan;
    bad_weight_nan.shape_weight = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(RoiPatchLibrary(temp, bad_weight_nan), irt::Exception);

    RoiPatchConfig bad_crop_fp32;
    bad_crop_fp32.method    = RoiPatchMethod::Crop;
    bad_crop_fp32.precision = irt::model::ModelPrecision::FP32;
    EXPECT_THROW(RoiPatchLibrary(temp, bad_crop_fp32), irt::Exception);

    RoiPatchConfig bad_cal_samples;
    bad_cal_samples.max_calibration_samples = 0;
    EXPECT_THROW(RoiPatchLibrary(temp, bad_cal_samples), irt::Exception);

    RoiPatchConfig bad_fp8_size;
    bad_fp8_size.precision  = irt::model::ModelPrecision::FP8;
    bad_fp8_size.input_size = 144; // (144/16)^2 + 5 = 86 > 77
    EXPECT_THROW(RoiPatchLibrary(temp, bad_fp8_size), irt::Exception);

    const auto temp_engine = std::filesystem::temp_directory_path() / "inferrt_patch_invalid_crop.engine";
    {
        std::ofstream out(temp_engine, std::ios::binary);
        out << "dummy";
    }
    RoiPatchConfig crop_engine;
    crop_engine.method = RoiPatchMethod::Crop;
    EXPECT_THROW(RoiPatchLibrary(temp_engine, crop_engine), irt::Exception);
    std::filesystem::remove(temp_engine);

    SAMImagePredictorConfig sam_fp8;
    sam_fp8.model_precision = irt::model::ModelPrecision::FP8;
    EXPECT_THROW((void)SAMImagePredictor{sam_fp8}, irt::Exception);

    std::filesystem::remove(temp);
    EXPECT_THROW(RoiPatchLibrary(temp, RoiPatchConfig{}), irt::Exception);

    FeatureExtractionConfig feat_fp8;
    feat_fp8.model_precision = irt::model::ModelPrecision::FP8;
    EXPECT_THROW(validateFeatureExtractionConfig(feat_fp8, "test"), irt::Exception);
}

TEST(RoiPatchLibraryTest, GeometryLetterboxAndTileLayoutMatchReference)
{
    using namespace irt::features::patch;

    std::vector<uint8_t> masks;
    Meta                 m{};
    RoiFeatureItem       wide{1, {}, {10.f, 20.f, 170.f, 100.f}, {}}; // 160x80
    ASSERT_TRUE(buildGeometry(wide, {400, 400}, {80, 80}, m, masks));
    EXPECT_FLOAT_EQ(m.padX, 0.0f);
    EXPECT_FLOAT_EQ(m.padY, 0.0f);
    applyLetterbox(m, 80);
    EXPECT_NEAR(m.padX, 0.0f, 1e-5f);
    EXPECT_NEAR(m.padY, 20.0f, 1e-5f);
    // Center of 80x80 canvas (40, 40) maps to center of ROI (90, 60) minus 0.5 pixel-center offset.
    EXPECT_NEAR(m.m[0] * 40.0f + m.m[1] * 40.0f + m.m[2], 89.5f, 1e-4f);
    EXPECT_NEAR(m.m[3] * 40.0f + m.m[4] * 40.0f + m.m[5], 59.5f, 1e-4f);

    auto check_layout = [&](float rw, float rh, int expected_parts, int expected_width)
    {
        Meta                 unit{};
        std::vector<uint8_t> local_masks;
        RoiFeatureItem       item{1, {}, {0.f, 0.f, rw, rh}, {}};
        ASSERT_TRUE(buildGeometry(item, {20000, 20000}, {1, 1}, unit, local_masks));
        const auto layout = computeTileLayout(unit);
        EXPECT_EQ(layout.parts, expected_parts);
        EXPECT_EQ(layout.width, expected_width);
    };
    check_layout(64, 64, 1, 48);
    check_layout(144, 48, 1, 144);
    check_layout(384, 48, 1, 384);
    check_layout(480, 48, 2, 240);
    check_layout(48, 480, 2, 240);

    Meta                 extreme{};
    std::vector<uint8_t> extreme_masks;
    ASSERT_TRUE(buildGeometry({1, {}, {0.f, 0.f, 9000.f, 1.f}, {}}, {20000, 20000}, {1, 1}, extreme, extreme_masks));
    EXPECT_THROW(computeTileLayout(extreme), irt::Exception);
}

TEST(RoiPatchLibraryTest, ShapeCoverageGpuMatchesHostReference)
{
    using namespace irt::features::patch;

    PatchStream       stream;
    PatchDeviceBuffer d_meta, d_mask, d_area;
    std::vector<Meta> metas;
    std::vector<uint8_t> masks;

    // 1. Axis-aligned Stretch rect
    {
        Meta m{};
        ASSERT_TRUE(buildGeometry({1, {}, {20.f, 30.f, 140.f, 60.f}, {}}, {300, 300}, {80, 80}, m, masks));
        metas.push_back(m);
    }
    // 2. Thin Letterbox rect (padY > 0)
    {
        Meta m{};
        ASSERT_TRUE(buildGeometry({2, {}, {10.f, 10.f, 170.f, 26.f}, {}}, {300, 300}, {80, 80}, m, masks));
        applyLetterbox(m, 80);
        metas.push_back(m);
    }
    // 3. Polygon ROI under Letterbox
    {
        Meta m{};
        RoiFeatureItem poly{3, {}, {}, {{30.f, 30.f}, {150.f, 40.f}, {90.f, 160.f}}};
        ASSERT_TRUE(buildGeometry(poly, {300, 300}, {80, 80}, m, masks));
        applyLetterbox(m, 80);
        metas.push_back(m);
    }

    const int n = static_cast<int>(metas.size());
    std::vector<uint8_t> host_area(size_t(n) * 16, 0);
    shapeCoverageHost(metas.data(), masks.data(), n, 300, 300, 80, 80, host_area.data());

    checkGpu(cudaMemcpyAsync(d_meta.as<Meta>(n), metas.data(), size_t(n) * sizeof(Meta), cudaMemcpyHostToDevice,
                             stream.s));
    checkGpu(cudaMemcpyAsync(d_mask.as<uint8_t>(masks.size()), masks.data(), masks.size(), cudaMemcpyHostToDevice,
                             stream.s));
    shapeCoverage(d_meta.as<Meta>(n), d_mask.as<uint8_t>(masks.size()), n, 300, 300, 80, 80,
                  d_area.as<uint8_t>(size_t(n) * 16), stream.s);
    std::vector<uint8_t> gpu_area(size_t(n) * 16, 0);
    checkGpu(cudaMemcpyAsync(gpu_area.data(), d_area.as<uint8_t>(size_t(n) * 16), gpu_area.size(),
                             cudaMemcpyDeviceToHost, stream.s));
    checkGpu(cudaStreamSynchronize(stream.s));

    for (size_t i = 0; i < host_area.size(); ++i)
        EXPECT_NEAR(int(gpu_area[i]), int(host_area[i]), 1) << "index=" << i;
}

TEST(RoiPatchLibraryTest, StageFrameProducesBitIdenticalSquareAndLocalOutputs)
{
    using namespace irt::features::patch;
    PatchStream stream;

    // A: Large odd-sized mono image -> triggers stageSquareMono (AVX2 gather) and stageLocalMono.
    cv::Mat mono(1201, 1599, CV_8UC1);
    cv::RNG rng(99);
    rng.fill(mono, cv::RNG::UNIFORM, 0, 255);

    std::vector<RoiFeatureItem> rois;
    for (int i = 0; i < 12; ++i)
    {
        float x = float(20 + i * 95);
        float y = float(15 + (i % 4) * 210);
        float w = (i % 3 == 0) ? 72.f : (i % 3 == 1) ? 140.f : 40.f;
        float h = (i % 3 == 2) ? 130.f : 48.f;
        rois.push_back({i, {}, {x, y, x + w, y + h}, {}});
    }

    // Compare staged vs un-staged square Letterbox cropDirect (packed FP16).
    {
        std::vector<Meta>    metas_staged, metas_direct;
        std::vector<uint8_t> masks_staged, masks_direct;
        for (const auto &r : rois)
        {
            Meta m{};
            ASSERT_TRUE(buildGeometry(r, mono.size(), {80, 80}, m, masks_staged));
            applyLetterbox(m, 80);
            metas_staged.push_back(m);
            metas_direct.push_back(m);
        }
        PatchPinnedBuffer upload;
        PatchDeviceBuffer src_staged, src_direct, meta_direct, out_staged, out_direct, w_staged, w_direct;
        auto *dev_staged = stageFrame(mono, metas_staged, masks_staged, 80, 80, upload, src_staged, stream.s);

        const size_t full_bytes = mono.total() * mono.channels();
        auto        *dev_full   = src_direct.as<uint8_t>(full_bytes);
        checkGpu(cudaMemcpy2DAsync(dev_full, size_t(mono.cols), mono.data, mono.step, size_t(mono.cols), mono.rows,
                                   cudaMemcpyHostToDevice, stream.s));
        auto *dev_meta = meta_direct.as<Meta>(metas_direct.size());
        checkGpu(cudaMemcpyAsync(dev_meta, metas_direct.data(), metas_direct.size() * sizeof(Meta),
                                 cudaMemcpyHostToDevice, stream.s));

        const int    n         = int(rois.size());
        const size_t out_bytes = size_t(n) * 25 * 768 * sizeof(uint16_t);
        auto        *o1        = out_staged.need(out_bytes);
        auto        *o2        = out_direct.need(out_bytes);
        auto        *wt1       = w_staged.as<float>(size_t(n) * 25);
        auto        *wt2       = w_direct.as<float>(size_t(n) * 25);

        cropDirect(dev_staged + metas_staged.size() * sizeof(Meta), mono.cols, mono.rows, mono.cols, 1,
                   reinterpret_cast<Meta *>(dev_staged), nullptr, n, 80, 80, o1, 1, true, 5, wt1, true, stream.s);
        cropDirect(dev_full, mono.cols, mono.rows, mono.cols, 1, dev_meta, nullptr, n, 80, 80, o2, 1, true, 5, wt2,
                   true, stream.s);

        std::vector<uint8_t> h_o1(out_bytes), h_o2(out_bytes);
        std::vector<float>   h_w1(size_t(n) * 25), h_w2(size_t(n) * 25);
        checkGpu(cudaMemcpyAsync(h_o1.data(), o1, out_bytes, cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaMemcpyAsync(h_o2.data(), o2, out_bytes, cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaMemcpyAsync(h_w1.data(), wt1, h_w1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaMemcpyAsync(h_w2.data(), wt2, h_w2.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaStreamSynchronize(stream.s));
        EXPECT_EQ(h_o1, h_o2);
        EXPECT_EQ(h_w1, h_w2);
    }

    // Compare staged vs un-staged localInput (Crop 48xW, FP16).
    {
        std::vector<Meta>    metas_staged, metas_direct;
        std::vector<uint8_t> masks;
        std::vector<CropTile> tiles;
        for (int i = 0; i < int(rois.size()); ++i)
        {
            Meta m{};
            ASSERT_TRUE(buildGeometry(rois[i], mono.size(), {1, 1}, m, masks));
            metas_staged.push_back(m);
            metas_direct.push_back(m);
            auto layout = computeTileLayout(m);
            if (layout.width == 144)
                tiles.push_back({i, 0, layout.parts});
        }
        if (!tiles.empty())
        {
            PatchPinnedBuffer upload;
            PatchDeviceBuffer src_staged, src_direct, meta_direct, tile_dev, out_staged, out_direct, m_staged, m_direct;
            auto *dev_staged = stageFrame(mono, metas_staged, masks, 1, 1, upload, src_staged, stream.s);
            auto *dev_full   = src_direct.as<uint8_t>(mono.total());
            checkGpu(cudaMemcpy2DAsync(dev_full, size_t(mono.cols), mono.data, mono.step, size_t(mono.cols), mono.rows,
                                       cudaMemcpyHostToDevice, stream.s));
            auto *dev_meta = meta_direct.as<Meta>(metas_direct.size());
            checkGpu(cudaMemcpyAsync(dev_meta, metas_direct.data(), metas_direct.size() * sizeof(Meta),
                                     cudaMemcpyHostToDevice, stream.s));
            auto *dev_tiles = tile_dev.as<CropTile>(tiles.size());
            checkGpu(cudaMemcpyAsync(dev_tiles, tiles.data(), tiles.size() * sizeof(CropTile), cudaMemcpyHostToDevice,
                                     stream.s));

            const int    nt        = int(tiles.size());
            const int    patches   = nt * (144 / 16) * 3;
            const size_t out_bytes = size_t(patches) * 768 * sizeof(uint16_t);
            auto        *o1        = out_staged.need(out_bytes);
            auto        *o2        = out_direct.need(out_bytes);
            auto        *mk1       = m_staged.as<float>(patches);
            auto        *mk2       = m_direct.as<float>(patches);

            localInput(dev_staged + metas_staged.size() * sizeof(Meta), mono.cols, mono.rows, mono.cols, 1,
                       reinterpret_cast<Meta *>(dev_staged), nullptr, dev_tiles, nt, 144, o1, false, mk1, stream.s);
            localInput(dev_full, mono.cols, mono.rows, mono.cols, 1, dev_meta, nullptr, dev_tiles, nt, 144, o2, false,
                       mk2, stream.s);

            std::vector<uint8_t> h_o1(out_bytes), h_o2(out_bytes);
            std::vector<float>   h_m1(patches), h_m2(patches);
            checkGpu(cudaMemcpyAsync(h_o1.data(), o1, out_bytes, cudaMemcpyDeviceToHost, stream.s));
            checkGpu(cudaMemcpyAsync(h_o2.data(), o2, out_bytes, cudaMemcpyDeviceToHost, stream.s));
            checkGpu(cudaMemcpyAsync(h_m1.data(), mk1, size_t(patches) * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
            checkGpu(cudaMemcpyAsync(h_m2.data(), mk2, size_t(patches) * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
            checkGpu(cudaStreamSynchronize(stream.s));
            EXPECT_EQ(h_o1, h_o2);
            EXPECT_EQ(h_m1, h_m2);
        }
    }

    // B: Large BGR image -> triggers sparse bounding box merging.
    cv::Mat bgr(1200, 1600, CV_8UC3);
    rng.fill(bgr, cv::RNG::UNIFORM, 0, 255);
    std::vector<RoiFeatureItem> sparse_rois{
        {0, {}, {0.f, 0.f, 64.f, 64.f}, {}},
        {1, {}, {1200.f, 900.f, 1300.f, 1000.f}, {}},
    };
    std::vector<Meta>    metas_staged, metas_direct;
    std::vector<uint8_t> masks;
    for (const auto &r : sparse_rois)
    {
        Meta m{};
        ASSERT_TRUE(buildGeometry(r, bgr.size(), {80, 80}, m, masks));
        metas_staged.push_back(m);
        metas_direct.push_back(m);
    }
    PatchPinnedBuffer upload;
    PatchDeviceBuffer src_staged, src_direct, meta_direct, out_staged, out_direct, w_staged, w_direct;
    auto             *dev_staged = stageFrame(bgr, metas_staged, masks, 80, 80, upload, src_staged, stream.s);
    const size_t      full_bytes = bgr.total() * bgr.channels();
    auto             *dev_full   = src_direct.as<uint8_t>(full_bytes);
    checkGpu(cudaMemcpy2DAsync(dev_full, size_t(bgr.cols) * 3, bgr.data, bgr.step, size_t(bgr.cols) * 3, bgr.rows,
                               cudaMemcpyHostToDevice, stream.s));
    auto *dev_meta = meta_direct.as<Meta>(metas_direct.size());
    checkGpu(cudaMemcpyAsync(dev_meta, metas_direct.data(), metas_direct.size() * sizeof(Meta), cudaMemcpyHostToDevice,
                             stream.s));
    const size_t out_bytes = size_t(2) * 25 * 768 * sizeof(uint16_t);
    auto        *o1        = out_staged.need(out_bytes);
    auto        *o2        = out_direct.need(out_bytes);
    auto        *wt1       = w_staged.as<float>(50);
    auto        *wt2       = w_direct.as<float>(50);
    cropDirect(dev_staged + metas_staged.size() * sizeof(Meta), bgr.cols, bgr.rows, bgr.cols * 3, 3,
               reinterpret_cast<Meta *>(dev_staged), nullptr, 2, 80, 80, o1, 1, true, 5, wt1, false, stream.s);
    cropDirect(dev_full, bgr.cols, bgr.rows, bgr.cols * 3, 3, dev_meta, nullptr, 2, 80, 80, o2, 1, true, 5, wt2, false,
               stream.s);
    std::vector<uint8_t> h_o1(out_bytes), h_o2(out_bytes);
    checkGpu(cudaMemcpyAsync(h_o1.data(), o1, out_bytes, cudaMemcpyDeviceToHost, stream.s));
    checkGpu(cudaMemcpyAsync(h_o2.data(), o2, out_bytes, cudaMemcpyDeviceToHost, stream.s));
    checkGpu(cudaStreamSynchronize(stream.s));
    EXPECT_EQ(h_o1, h_o2);
    std::vector<uint8_t> host(out_bytes);
    cropHost(bgr.data, bgr.cols, bgr.rows, bgr.step, 3, metas_direct.data(), nullptr, 2, 80, 80, host.data(), 1,
             true, 5, nullptr, false);
    EXPECT_EQ(host, h_o2);
}

TEST(RoiPatchLibraryTest, EncodedPatchesOutliveFrameAndEncoderAndMapTargetIds)
{
    const auto *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 ViT-S/16 weights";
    RoiPatchConfig config;
    config.method    = RoiPatchMethod::Crop;
    config.max_batch = 2;
    cv::Mat frame(96, 192, CV_8UC3);
    cv::RNG(4321).fill(frame, cv::RNG::UNIFORM, 0, 255);
    std::vector<RoiFeatureItem> items{
        {11, {},    {0, 0, 64, 96}},
        {22, {},  {64, 0, 128, 96}},
        {33, {}, {128, 0, 192, 96}}
    };
    auto query = [&]
    {
        RoiPatchLibrary encoder(weights, config);
        auto            copy = frame.clone();
        auto            rows = items;
        for (auto &row : rows) row.roi_id = 0;
        auto encoded = encoder.encode(copy, rows);
        copy.setTo(0);
        return encoded;
    }();
    config.max_batch = 1;
    RoiPatchLibrary gallery(weights, config);
    EXPECT_THROW(gallery.search(query), irt::Exception);
    gallery.append(frame, items);
    auto       other     = gallery.encode(frame, {items[1]});
    auto       direct    = gallery.search(frame, items, 3);
    const auto sameBatch = gallery.search(gallery.encode(frame, items), 3);
    auto       first     = gallery.search(query, 1);
    ASSERT_EQ(first.size(), 3U);
    EXPECT_EQ(gallery.search(other, 2).at(0).at(0).roi_id, 22);
    auto again = gallery.search(query, 3);
    for (size_t i = 0; i < items.size(); ++i)
    {
        EXPECT_EQ(first.at(i).at(0).roi_id, items[i].roi_id);
        ASSERT_EQ(again.at(i).size(), 3U);
        for (size_t j = 0; j < 3; ++j)
        {
            EXPECT_EQ(again[i][j].roi_id, direct.at(i).at(j).roi_id);
            EXPECT_FLOAT_EQ(sameBatch.at(i).at(j).score, direct[i][j].score);
            // Different batch sizes can select different half-precision GEMMs.
            EXPECT_NEAR(again[i][j].score, direct[i][j].score, 5e-4f);
        }
    }
    EXPECT_THROW(gallery.search(query, 51), irt::Exception);
    EXPECT_TRUE(gallery.search(gallery.encode(frame, {})).empty());
}

TEST(RoiPatchLibraryTest, BuildsAndCachesEngineFromWeightsFile)
{
    const char *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_WEIGHTS or ROI_DINO_WEIGHTS to DINOv3 weights (.wts/.safetensors/.pt)";

    const std::filesystem::path src(weights);
    if (!std::filesystem::is_regular_file(src))
        GTEST_SKIP() << "Weights file not found: " << src;

    const auto temp_dir      = makeTempDir("inferrt_patch_weights");
    const auto local_weights = linkOrCopyFile(src, temp_dir / ("dinov3_patch_test" + src.extension().string()));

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
    const auto unrelated  = temp_dir / "gallery.index.tmp";
    std::ofstream(unrelated) << "keep";
    std::vector<std::vector<RoiPatchHit>> first_ranks;
    {
        RoiPatchLibrary bank(local_weights, cfg);
        bank.append(image, items);
        bank.saveIndex(index_file);
        first_ranks = bank.search(image, items, 3);
        EXPECT_EQ(first_ranks[0][0].roi_id, 10);
        EXPECT_EQ(first_ranks[4][0].roi_id, 13);
    }

    std::string marker;
    std::ifstream(unrelated) >> marker;
    EXPECT_EQ(marker, "keep");
    size_t                engine_count = 0;
    std::filesystem::path engine;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(cfg.cache_dir))
    {
        if (entry.path().extension() == ".engine")
        {
            engine = entry.path();
            ++engine_count;
        }
    }
    EXPECT_EQ(engine_count, 1U);
    ASSERT_FALSE(engine.empty());
    const auto stamp = std::filesystem::last_write_time(engine);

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
        const auto cl                        = cached.cluster(hc);
        ASSERT_EQ(cl.labels.size(), 6U);
        EXPECT_EQ(cl.labels[0], cl.labels[2]);
        EXPECT_EQ(cl.labels[3], cl.labels[5]);
        EXPECT_NE(cl.labels[0], cl.labels[3]);
    }

    EXPECT_EQ(std::filesystem::last_write_time(engine), stamp);
    std::ofstream(engine, std::ios::binary | std::ios::trunc).close();
    RoiPatchLibrary rebuilt(local_weights, cfg);
    rebuilt.append(image, items);
    EXPECT_EQ(rebuilt.search(image, items).at(0).at(0).roi_id, 10);
    EXPECT_EQ(std::filesystem::file_size(engine), 0u);
    bool replaced = false;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(cfg.cache_dir))
        if (entry.path().extension() == ".engine" && entry.path() != engine && entry.file_size() > 0)
            replaced = true;
    EXPECT_TRUE(replaced);

    cfg.cache_dir = unrelated; // A regular file prevents cache creation.
    RoiPatchLibrary uncached(local_weights, cfg);
    uncached.append(image, items);
    EXPECT_EQ(uncached.search(image, items).at(0).at(0).roi_id, 10);
    EXPECT_EQ(std::filesystem::file_size(unrelated), 4u);

    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
}

TEST(RoiPatchLibraryTest, StretchFp16PackedMatchesFp32AndCpuPreprocess)
{
    const char *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_WEIGHTS or ROI_DINO_WEIGHTS";
    const std::filesystem::path src(weights);
    if (!std::filesystem::is_regular_file(src))
        GTEST_SKIP() << "Weights file not found: " << src;

    const auto temp_dir      = makeTempDir("inferrt_patch_stretch_cmp");
    const auto local_weights = linkOrCopyFile(src, temp_dir / ("dinov3_stretch" + src.extension().string()));

    cv::Mat image(128, 256, CV_8UC3);
    cv::RNG rng(7);
    rng.fill(image, cv::RNG::UNIFORM, 0, 255);
    cv::circle(image, {64, 64}, 24, cv::Scalar(10, 200, 240), -1);
    cv::rectangle(image, {150, 20, 220, 100}, cv::Scalar(220, 40, 20), -1);
    std::vector<RoiFeatureItem> items{
        {1, {}, {24, 24, 104, 104}, {}},
        {2, {}, {140, 16, 230, 110}, {}},
    };

    RoiPatchConfig fp32_cfg;
    fp32_cfg.method     = RoiPatchMethod::Stretch;
    fp32_cfg.precision  = irt::model::ModelPrecision::FP32;
    fp32_cfg.max_batch  = 8;
    fp32_cfg.cache_dir  = temp_dir / "cache";

    RoiPatchConfig fp16_cfg = fp32_cfg;
    fp16_cfg.precision      = irt::model::ModelPrecision::FP16;

    RoiPatchConfig cpu_cfg     = fp16_cfg;
    cpu_cfg.preprocess_backend = irt::PreprocessBackend::CPU;

    RoiPatchLibrary lib32(local_weights, fp32_cfg);
    lib32.append(image, items);
    const auto r32 = lib32.search(image, items, 2);

    RoiPatchLibrary lib16(local_weights, fp16_cfg);
    lib16.append(image, items);
    const auto r16 = lib16.search(image, items, 2);

    RoiPatchLibrary lib_cpu(local_weights, cpu_cfg);
    lib_cpu.append(image, items);
    const auto r_cpu = lib_cpu.search(image, items, 2);

    ASSERT_EQ(r32.size(), 2u);
    for (size_t i = 0; i < 2; ++i)
    {
        EXPECT_EQ(r16[i][0].roi_id, r32[i][0].roi_id);
        EXPECT_EQ(r_cpu[i][0].roi_id, r16[i][0].roi_id);
        EXPECT_NEAR(r16[i][0].score, r32[i][0].score, 1e-2f);
        EXPECT_NEAR(r16[i][1].score, r32[i][1].score, 1e-2f);
        EXPECT_NEAR(r_cpu[i][0].score, r16[i][0].score, 2e-3f);
    }

    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
}

TEST(RoiPatchLibraryTest, LetterboxFp16ShapeWeightDiscriminatesAspectRatio)
{
    const char *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_WEIGHTS or ROI_DINO_WEIGHTS";
    const std::filesystem::path src(weights);
    if (!std::filesystem::is_regular_file(src))
        GTEST_SKIP() << "Weights file not found: " << src;

    const auto temp_dir      = makeTempDir("inferrt_patch_letterbox");
    const auto local_weights = linkOrCopyFile(src, temp_dir / ("dinov3_letterbox" + src.extension().string()));

    cv::Mat image(256, 256, CV_8UC3, cv::Scalar(40, 120, 200));
    // Identical texture in a wide ROI and a tall ROI.
    RoiFeatureItem wide{101, {}, {10, 20, 170, 50}, {}};   // 160x30
    RoiFeatureItem tall{102, {}, {180, 10, 210, 170}, {}}; // 30x160

    RoiPatchConfig cfg;
    cfg.method     = RoiPatchMethod::Letterbox;
    cfg.precision  = irt::model::ModelPrecision::FP16;
    cfg.max_batch  = 8;
    cfg.cache_dir  = temp_dir / "cache";

    RoiPatchLibrary bank(local_weights, cfg);
    bank.append(image, {wide, tall});
    const auto hits = bank.search(image, {wide, tall}, 2);
    ASSERT_EQ(hits.size(), 2u);
    EXPECT_EQ(hits[0][0].roi_id, 101);
    EXPECT_EQ(hits[1][0].roi_id, 102);
    EXPECT_GT(hits[0][0].score - hits[0][1].score, 0.10f);
    EXPECT_GT(hits[1][0].score - hits[1][1].score, 0.10f);

    const auto index_file = temp_dir / "letterbox.index";
    bank.saveIndex(index_file);

    RoiPatchConfig cpu_cfg     = cfg;
    cpu_cfg.preprocess_backend = irt::PreprocessBackend::CPU;
    RoiPatchLibrary cpu_reader(local_weights, cpu_cfg);
    cpu_reader.loadIndex(index_file);
    const auto cpu_hits = cpu_reader.search(image, {wide, tall}, 2);
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j)
        {
            EXPECT_EQ(cpu_hits[i][j].roi_id, hits[i][j].roi_id);
            EXPECT_NEAR(cpu_hits[i][j].score, hits[i][j].score, 2e-3f);
        }

    irt::ops::HDBSCANConfig hc;
    hc.min_cluster_size = hc.min_samples = 2;
    EXPECT_EQ(bank.cluster(hc).labels.size(), 2u);

    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
}

TEST(PatchSearchTest, EmptyAndPartialRowsNeverReadMissingCandidates)
{
    using namespace irt::features::patch;
    PatchStream stream;
    constexpr int k = 16, rows = 48;
    PatchDeviceBuffer scores, ids, best, valid, pairs, hits;
    auto *input = scores.as<float>(rows);
    auto *keys  = ids.as<int>(k);
    auto *top   = best.as<float>(k);
    auto *fine  = pairs.as<Hit>(k);
    auto *out   = hits.as<Hit>(k);
    Vectors bank;
    bank.valid = valid.as<uint8_t>(rows);
    checkGpu(cudaMemsetAsync(bank.valid, 1, rows, stream.s));
    // An invalid ID must never index bank.valid or reach a patch read.
    PatchDeviceBuffer patch;
    bank.stride = 1;
    bank.patch = patch.as<__half>(rows);
    checkGpu(cudaMemsetAsync(bank.patch, 0, rows * sizeof(__half), stream.s));
    std::vector<float> host(rows, std::numeric_limits<float>::quiet_NaN());
    std::vector<Hit> result(k);
    for (int count : {0, 7, 33, rows})
    {
        SCOPED_TRACE(count);
        if (count > 7)
        {
            host[0] = std::numeric_limits<float>::infinity();
            host[1] = -host[0];
            host[4] = host[6] = 0.5f;
        }
        checkGpu(cudaMemcpyAsync(input, host.data(), rows * sizeof(float), cudaMemcpyHostToDevice, stream.s));
        mergeCandidates(input, rows, nullptr, nullptr, 1, count, 0, k, top, keys, true, stream.s);
        if (count == rows)
            mergeCandidates(input + 4, rows, nullptr, nullptr, 1, 1, rows - 1, k, top, keys, false, stream.s);
        rankPatches(bank, bank, 1, 1, 1, k, keys, top, 0, 0.4f, 0.0f, fine, stream.s);
        checkGpu(cudaMemsetAsync(out, 0, k * sizeof(Hit), stream.s));
        selectRanked(fine, 1, k, k, out, stream.s);
        checkGpu(cudaMemcpyAsync(result.data(), out, k * sizeof(Hit), cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaStreamSynchronize(stream.s));
        int n = 0;
        if (count > 7)
        {
            EXPECT_EQ(result[n++].id, 4);
            EXPECT_EQ(result[n++].id, 6);
        }
        if (count == rows)
            EXPECT_EQ(result[n++].id, rows - 1);
        for (; n < k; ++n)
            EXPECT_EQ(result[n].id, -1);
    }
}

TEST(PatchSearchTest, SmallAndDirectSelectionExcludeNonfiniteScores)
{
    using namespace irt::features::patch;
    PatchStream stream;
    constexpr int n = 6;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const __half values[n] = {__float2half(1), __float2half(nan), __float2half(-inf),
                              __float2half(0.5f), __float2half(inf), __float2half(nan)};
    PatchDeviceBuffer cls, ids, pairs, hits, valid;
    Vectors bank;
    bank.stride = 1;
    bank.cls = cls.as<__half>(n);
    bank.valid = valid.as<uint8_t>(n);
    checkGpu(cudaMemcpyAsync(bank.cls, values, sizeof(values), cudaMemcpyHostToDevice, stream.s));
    checkGpu(cudaMemsetAsync(bank.valid, 0, n, stream.s));
    auto *keys = ids.as<int>(n);
    auto *fine = pairs.as<Hit>(n);
    auto *out  = hits.as<Hit>(n);
    smallCandidates(bank, bank, 1, 1, 0, n, n - 1, keys, nullptr, stream.s);
    for (int k : {n - 1, n})
    {
        rankPatches(bank, bank, 1, 1, 1, k, k == n ? nullptr : keys, nullptr, 0, 0.4f, 0.0f, fine, stream.s);
        selectRanked(fine, 1, k, k, out, stream.s);
        Hit result[n];
        checkGpu(cudaMemcpyAsync(result, out, k * sizeof(Hit), cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaStreamSynchronize(stream.s));
        EXPECT_EQ(result[0].id, 0);
        EXPECT_EQ(result[1].id, 3);
        EXPECT_FLOAT_EQ(result[1].score, 0.5f);
        for (int j = 2; j < k; ++j)
            EXPECT_EQ(result[j].id, -1);
    }
}

TEST(HalfEncoderTest, CapturedSegmentsRemainValidWithinRowBucket)
{
    using namespace irt::features::patch;
    // Exercise the encoder directly. The public crop packer splits at 4096 rows.
    // Both segment counts below select the same 4224-row, 304-tile graph.
    constexpr int dim = 384;
    HalfEncoderWeights weights;
    weights.layers.resize(12 * (12 * dim * dim * sizeof(__half) + 15 * dim * sizeof(float)));
    weights.patch.resize(dim * ((768 + 1 + 5) * sizeof(__half) + 2 * sizeof(float)));
    weights.rope.resize(128 * 2 * 64 * sizeof(__half));
    PatchStream stream;
    std::unique_ptr<HalfEncoder, decltype(&destroyHalfEncoder)> encoder(
        createHalfEncoder(dim, stream.s, weights), destroyHalfEncoder);
    PatchDeviceBuffer segments, pixels, embeddings, cls, patches;
    auto *table = segments.as<int2>(301);
    auto *input = pixels.as<__half>(301 * 9 * 768);
    auto *embedding = embeddings.as<__half>(301 * 9 * dim);
    auto *output = cls.as<float>(301 * dim);
    auto *patch = patches.as<float>(301 * 9 * dim);
    checkGpu(cudaMemsetAsync(input, 0, pixels.capacity(), stream.s));
    for (int count : {299, 301, 299})
    {
        std::vector<int2> host(count);
        for (int i = 0; i < count; ++i) host[i] = make_int2(i * 14, 14);
        checkGpu(cudaMemcpyAsync(table, host.data(), count * sizeof(int2), cudaMemcpyHostToDevice, stream.s));
        checkGpu(cudaMemsetAsync(output, 0xff, cls.capacity(), stream.s));
        encodeHalf(encoder.get(), count * 14, count, count * 9, count, 0, table, input, embedding, output, patch);
        std::vector<float> result(count * dim);
        checkGpu(cudaMemcpyAsync(result.data(), output, result.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaStreamSynchronize(stream.s));
        EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](float x) { return x == 0.0f; })) << count;
    }
}

TEST(RoiPatchLibraryTest, CropFp16HalfEncoderHandlesSquareWideTallExtremeAndPolygon)
{
    const char *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_WEIGHTS or ROI_DINO_WEIGHTS";
    const std::filesystem::path src(weights);
    if (!std::filesystem::is_regular_file(src))
        GTEST_SKIP() << "Weights file not found: " << src;

    const auto temp_dir      = makeTempDir("inferrt_patch_crop_fp16");
    const auto local_weights = linkOrCopyFile(src, temp_dir / ("dinov3_crop" + src.extension().string()));

    cv::Mat image(600, 600, CV_8UC3, cv::Scalar(30, 30, 30));
    // Distinct patterns for square, 3:1 wide, 1:3 tall, 10:1 extreme strip, and triangle polygon.
    cv::rectangle(image, {20, 20, 100, 100}, cv::Scalar(220, 40, 40), -1);
    cv::rectangle(image, {20, 140, 164, 188}, cv::Scalar(40, 220, 40), -1);
    cv::rectangle(image, {220, 20, 268, 164}, cv::Scalar(40, 40, 220), -1);
    cv::rectangle(image, {20, 240, 500, 288}, cv::Scalar(220, 220, 40), -1);
    std::vector<cv::Point> tri{{350, 350}, {520, 370}, {420, 520}};
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{tri}, cv::Scalar(200, 40, 220));

    std::vector<RoiFeatureItem> gallery{
        {1, {}, {20, 20, 100, 100}, {}},    // square
        {2, {}, {20, 140, 164, 188}, {}},   // 3:1 wide
        {3, {}, {220, 20, 268, 164}, {}},   // 1:3 tall (vertical transposition)
        {4, {}, {20, 240, 500, 288}, {}},   // 10:1 extreme (2 tiles)
        {5, {}, {}, {{350, 350}, {520, 370}, {420, 520}}},
    };
    // Pad gallery to 10 items (>5 and <=32) to exercise smallCandidates path.
    for (int i = 0; i < 5; ++i)
    {
        auto copy   = gallery[i];
        copy.roi_id = 100 + i;
        gallery.push_back(copy);
    }

    RoiPatchConfig cfg;
    cfg.method    = RoiPatchMethod::Crop;
    cfg.precision = irt::model::ModelPrecision::FP16;
    cfg.max_batch = 16;
    cfg.cache_dir = temp_dir / "cache";

    RoiPatchLibrary bank(local_weights, cfg);
    bank.append(image, gallery);
    const auto hits = bank.search(image, {gallery[0], gallery[1], gallery[2], gallery[3], gallery[4]}, 3);
    ASSERT_EQ(hits.size(), 5u);
    for (size_t i = 0; i < 5; ++i)
    {
        EXPECT_EQ(hits[i][0].roi_id, gallery[i].roi_id);
        EXPECT_GT(hits[i][0].score, 0.99f);
    }

    const auto index_file = temp_dir / "crop.index";
    bank.saveIndex(index_file);

    RoiPatchConfig cpu_cfg     = cfg;
    cpu_cfg.preprocess_backend = irt::PreprocessBackend::CPU;
    RoiPatchLibrary cpu_reader(local_weights, cpu_cfg);
    cpu_reader.loadIndex(index_file);
    const auto cpu_hits = cpu_reader.search(image, {gallery[0], gallery[1], gallery[2], gallery[3], gallery[4]}, 3);
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = 0; j < 3; ++j)
        {
            EXPECT_EQ(cpu_hits[i][j].roi_id, hits[i][j].roi_id);
            EXPECT_NEAR(cpu_hits[i][j].score, hits[i][j].score, 2e-3f);
        }

    irt::ops::HDBSCANConfig hc;
    hc.min_cluster_size = hc.min_samples = 2;
    const auto cl                        = bank.cluster(hc);
    ASSERT_EQ(cl.labels.size(), 10u);
    for (size_t i = 0; i < 5; ++i)
        EXPECT_EQ(cl.labels[i], cl.labels[i + 5]);

    // Recompute the checksum with deliberately non-finite FP16 class tokens.
    // Exercise both the small-gallery shortlist and direct full-gallery ranking.
    std::array<uint64_t, 8> header{};
    std::ifstream input(index_file, std::ios::binary);
    ASSERT_TRUE(input.read(reinterpret_cast<char *>(header.data()), sizeof(header)));
    input.close();
    patch::PatchIndex index;
    index.engine = header[1];
    index.stride = header[2];
    index.method = static_cast<uint32_t>(cfg.method);
    index.flags = patch::PatchIndex::kFlagHasArea;
    index.shape_weight = 0.25f;
    index.read(index_file);
    const size_t row_bytes = index.stride * index.elemBytes();
    const auto partial = temp_dir / "partial.index";
    std::fill(index.cls.begin() + row_bytes, index.cls.end(), uint8_t{0xff});
    index.save(partial);
    cpu_reader.loadIndex(partial);
    for (int k : {3, 50})
    {
        const auto reduced = cpu_reader.search(image, {gallery[0]}, k);
        ASSERT_EQ(reduced.size(), 1U);
        ASSERT_EQ(reduced.front().size(), 1U);
        EXPECT_EQ(reduced.front().front().roi_id, gallery[0].roi_id);
    }
    EXPECT_THROW(cpu_reader.cluster(hc), irt::Exception);

    std::fill_n(index.cls.begin(), row_bytes, uint8_t{0xff});
    const auto empty = temp_dir / "empty.index";
    index.save(empty);
    cpu_reader.loadIndex(empty);
    const auto none = cpu_reader.search(image, {gallery[0]}, 3);
    ASSERT_EQ(none.size(), 1U);
    EXPECT_TRUE(none.front().empty());

    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
}

#if INFERRT_ENABLE_ROI_FP8
TEST(RoiPatchLibraryTest, Fp8CacheCannotChooseCalibrationOrAlterPublishedRows)
{
    const auto *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 ViT-S/16 weights";
    const auto     dir = makeTempDir("inferrt_calibration");
    RoiPatchConfig cfg;
    cfg.precision = irt::model::ModelPrecision::FP8;
    cfg.cache_dir = dir;
    cfg.max_batch = 2;
    cv::Mat a(96, 96, CV_8UC3), b(96, 96, CV_8UC3, cv::Scalar(15, 30, 225));
    cv::RNG(56).fill(a, cv::RNG::UNIFORM, 0, 255);
    const std::vector<RoiFeatureItem> one{
        {1, {}, {4, 4, 88, 88}}
    };
    RoiPatchLibrary original(weights, cfg);
    original.append(a, one);
    original.saveIndex(dir / "a.idx");
    auto            first = original.encode(a, one);
    RoiPatchLibrary fresh(weights, cfg);
    EXPECT_THROW(fresh.encode(a, one), irt::Exception);
    EXPECT_THROW(fresh.calibrate({}), irt::Exception);
    fresh.calibrate({
        {b, one}
    });
    fresh.append(a, {
                        {1, {}, {4, 4, 88, 88}},
                        {2, {}, {4, 4, 88, 88}}
    });
    EXPECT_THROW(fresh.search(first), irt::Exception);
    EXPECT_THROW(fresh.calibrate({
                     {a, one}
    }),
                 irt::Exception);
    auto second = fresh.encode(a, one);
    fresh.saveIndex(dir / "b.idx");
    std::array<uint64_t, 8> header{};
    ASSERT_TRUE(
        std::ifstream(dir / "b.idx", std::ios::binary).read(reinterpret_cast<char *>(header.data()), sizeof(header)));
    patch::PatchIndex bad;
    bad.engine = header[1];
    bad.stride = header[2];
    bad.flags  = patch::PatchIndex::kFlagFp8;
    bad.read(dir / "b.idx");
    bad.ids[1] = bad.ids[0];
    bad.save(dir / "duplicate.idx");
    EXPECT_THROW(original.loadIndex(dir / "duplicate.idx"), irt::Exception);
    EXPECT_EQ(original.search(first).at(0).at(0).roi_id, 1);
    bad.ids[1]               = 2;
    bad.calibration_peaks[0] = std::numeric_limits<float>::quiet_NaN();
    bad.save(dir / "nan.idx");
    EXPECT_THROW(original.loadIndex(dir / "nan.idx"), irt::Exception);
    EXPECT_EQ(original.search(first).at(0).at(0).roi_id, 1);
    EXPECT_THROW(original.search(second), irt::Exception);
    original.loadIndex(dir / "b.idx");
    EXPECT_THROW(original.search(first), irt::Exception);
    EXPECT_EQ(original.search(second).at(0).at(0).roi_id, 1);
    original.loadIndex(dir / "a.idx");
    EXPECT_EQ(original.search(first).at(0).at(0).roi_id, 1);
    std::filesystem::remove_all(dir);
}
#endif

TEST(RoiPatchLibraryTest, Fp8ModesCalibrateSearchReloadAndCluster)
{
    const char *weights = resolvePatchWeightsEnv();
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_ROI_PATCH_WEIGHTS or ROI_DINO_WEIGHTS";
    const std::filesystem::path src(weights);
    if (!std::filesystem::is_regular_file(src))
        GTEST_SKIP() << "Weights file not found: " << src;

    const auto temp_dir      = makeTempDir("inferrt_patch_fp8");
    const auto local_weights = linkOrCopyFile(src, temp_dir / ("dinov3_fp8" + src.extension().string()));

#if !INFERRT_ENABLE_ROI_FP8
    RoiPatchConfig fp8_cfg;
    fp8_cfg.precision = irt::model::ModelPrecision::FP8;
    EXPECT_THROW(RoiPatchLibrary(local_weights, fp8_cfg), irt::Exception);
#else
    cv::Mat image(256, 512, CV_8UC3);
    cv::RNG rng(77);
    rng.fill(image, cv::RNG::UNIFORM, 20, 220);
    cv::rectangle(image, {10, 10, 90, 90}, cv::Scalar(240, 20, 20), -1);
    cv::rectangle(image, {110, 10, 260, 58}, cv::Scalar(20, 240, 20), -1);
    cv::rectangle(image, {280, 10, 328, 160}, cv::Scalar(20, 20, 240), -1);
    cv::rectangle(image, {10, 180, 490, 228}, cv::Scalar(240, 240, 20), -1);

    std::vector<RoiFeatureItem> base_items{
        {1, {}, {10, 10, 90, 90}, {}},
        {2, {}, {110, 10, 260, 58}, {}},
        {3, {}, {280, 10, 328, 160}, {}},
        {4, {}, {10, 180, 490, 228}, {}},
    };
    // 40 items (> 32) to exercise tiled cuBLASLt E4M3 search, plus small subset for smallCandidates.
    std::vector<RoiFeatureItem> gallery40;
    for (int i = 0; i < 40; ++i)
    {
        auto item   = base_items[size_t(i % 4)];
        item.roi_id = i + 1;
        gallery40.push_back(item);
    }

    for (auto method : {RoiPatchMethod::Stretch, RoiPatchMethod::Letterbox, RoiPatchMethod::Crop})
    {
        const auto method_dir = temp_dir / roiPatchMethodName(method);
        std::filesystem::create_directories(method_dir);
        const auto index_file = method_dir / "fp8.index";

        RoiPatchConfig cfg;
        cfg.method           = method;
        cfg.precision        = irt::model::ModelPrecision::FP8;
        cfg.max_batch        = 16;
        cfg.cache_dir        = method_dir / "cache";
        cfg.calibration_mode = RoiPatchCalibrationMode::All;

        RoiPatchLibrary lib(local_weights, cfg);
        // Searching before calibration/append/loadIndex must fail cleanly.
        EXPECT_THROW(lib.search(image, {base_items[0]}, 1), irt::Exception);

        lib.calibrate({{image, base_items}});
        lib.append(image, gallery40);
        lib.saveIndex(index_file);
        const auto hits = lib.search(image, base_items, 3);
        ASSERT_EQ(hits.size(), 4u);
        for (size_t i = 0; i < 4; ++i)
        {
            EXPECT_EQ((hits[i][0].roi_id - 1) % 4, int64_t(i));
            EXPECT_GT(hits[i][0].score, 0.90f);
        }

        // Fresh reader loads self-contained FP8 index (even without explicit calibrate()).
        RoiPatchLibrary reader(local_weights, cfg);
        reader.loadIndex(index_file);
        const auto reloaded = reader.search(image, base_items, 3);
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 3; ++j)
            {
                EXPECT_EQ(reloaded[i][j].roi_id, hits[i][j].roi_id);
                EXPECT_NEAR(reloaded[i][j].score, hits[i][j].score, 1e-5f);
            }

        irt::ops::HDBSCANConfig hc;
        hc.min_cluster_size = hc.min_samples = 2;
        const auto cl                        = reader.cluster(hc);
        EXPECT_EQ(cl.labels.size(), 40u);

        // Auto-calibration on first append without calling calibrate().
        RoiPatchConfig auto_cfg = cfg;
        auto_cfg.cache_dir      = method_dir / "auto_cache";
        RoiPatchLibrary auto_lib(local_weights, auto_cfg);
        auto_lib.append(image, std::vector<RoiFeatureItem>(gallery40.begin(), gallery40.begin() + 12));
        const auto auto_hits = auto_lib.search(image, base_items, 1);
        for (size_t i = 0; i < 4; ++i)
            EXPECT_EQ((auto_hits[i][0].roi_id - 1) % 4, int64_t(i));
    }

    // Cross-4096-tile tie-breaking in FP8 Stretch.
    {
        RoiPatchConfig tie_cfg;
        tie_cfg.method    = RoiPatchMethod::Stretch;
        tie_cfg.precision = irt::model::ModelPrecision::FP8;
        tie_cfg.max_batch = 50;
        tie_cfg.cache_dir = temp_dir / "stretch" / "cache";
        RoiPatchLibrary tie_lib(local_weights, tie_cfg);
        tie_lib.calibrate({{image, {base_items[0], base_items[1]}}});
        std::vector<RoiFeatureItem> copies(4100);
        for (size_t i = 0; i < copies.size(); ++i)
        {
            copies[i].roi_id = int64_t(10000 - i);
            copies[i].roi    = base_items[0].roi;
        }
        tie_lib.append(image, copies);
        RoiFeatureItem distinct = base_items[1];
        distinct.roi_id         = 1;
        tie_lib.append(image, {distinct});
        const auto rows = tie_lib.search(image, {copies.front(), distinct}, 50);
        ASSERT_EQ(rows.size(), 2u);
        ASSERT_EQ(rows[0].size(), 50u);
        EXPECT_EQ(rows[1][0].roi_id, 1);
        for (int j = 0; j < 50; ++j)
            EXPECT_EQ(rows[0][j].roi_id, copies[j].roi_id);
    }
#endif

    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
}
