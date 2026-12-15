/**
 * @file TestDinoRegionSearch.cpp
 * @brief DINO 区域检索的 CPU 单元测试：契约、几何、视图、描述子、量化与融合。
 *
 * 覆盖配置、坐标、视图覆盖、描述保真和双路候选行为。
 */

#include <gtest/gtest.h>
#include <chrono>
#include <thread>

#include <inferrt/core/Exception.hpp>
#include <inferrt/features/DinoRegionSearch.hpp>
#include "JsonHelpers.hpp"

#include "dino/DinoContracts.hpp"
#include "dino/DinoFeatureCache.hpp"
#include "dino/DinoProfile.hpp"
#include "dino/DinoIngest.hpp"
#include "dino/DinoIndexStore.hpp"
#include "dino/DinoDescriptors.hpp"
#include "dino/DinoFusion.hpp"
#include "dino/DinoGeometry.hpp"
#include "dino/DinoPaths.hpp"
#include "dino/DinoSimilarity.hpp"
#include "dino/DinoTopK.hpp"
#include "dino/DinoTypes.hpp"
#include "dino/DinoTime.hpp"
#include "dino/DinoViews.hpp"
#include "dino/DinoBackbone.hpp"
#include <cstdlib>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using irt::features::priv::DinoAffine;
using irt::features::priv::DinoCandidate;
using irt::features::priv::DinoFeatureGrid;
using irt::features::priv::DinoPoint;
using irt::features::priv::DinoRect;
using irt::features::priv::DinoRoi;
using irt::features::priv::DinoViewPlan;
using irt::features::priv::DinoViewPlanner;
using irt::features::priv::DinoDeadline;
using irt::features::priv::DinoFeatureGridCache;

using irt::features::priv::DinoCanonicalImage;
using irt::features::priv::DinoImageCache;

/** @brief 构造一个可预测特征的网格：每个 patch 的通道 0 编码为量化后的空间位置。 */
DinoFeatureGrid makeGrid(const int grid_height, const int grid_width, const int channels, const DinoViewPlan &plan)
{
    DinoFeatureGrid grid;
    grid.plan       = plan;
    grid.channels   = channels;
    grid.valid_area.assign(static_cast<size_t>(grid_height) * static_cast<size_t>(grid_width), 1.0F);
    grid.tokens.assign(static_cast<size_t>(grid_height) * static_cast<size_t>(grid_width) * static_cast<size_t>(channels),
                       0.0F);
    for (int row = 0; row < grid_height; ++row)
    {
        for (int col = 0; col < grid_width; ++col)
        {
            const auto index = static_cast<size_t>(row) * static_cast<size_t>(grid_width) + static_cast<size_t>(col);
            auto      *token = grid.tokens.data() + index * static_cast<size_t>(channels);
            token[0]         = static_cast<float>(row);
            token[1]         = static_cast<float>(col);
            token[2]         = 1.0F;
            irt::features::priv::dinoNormalizeVector(token, static_cast<size_t>(channels));
        }
    }
    return grid;
}

DinoViewPlan makePlan(const int image_width, const int image_height, const int patch = 16, const int edge = 512)
{
    DinoViewPlanner planner(patch, edge, 0.25, {512, 1024}, {128.0, 256.0, 448.0});
    return planner.makePlan(DinoRect{0.0, 0.0, static_cast<double>(image_width), static_cast<double>(image_height)},
                            image_width, image_height, true, -1);
}

} // namespace

// ---------------------------------------------------------------- 契约与配置

TEST(DinoRegionSearchContract, BboxAndPolygonAreMutuallyExclusive)
{
    const auto box = irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "bbox": [1, 2, 8, 9], "top_k": 3})");
    EXPECT_TRUE(box.roi.has_bbox);
    EXPECT_FALSE(box.roi.has_polygon);
    EXPECT_FLOAT_EQ(box.roi.bbox.x1, 8.0F);
    const auto polygon = irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "polygon": [[1, 2], [8, 2], [8, 9]]})");
    EXPECT_TRUE(polygon.roi.has_polygon);
    EXPECT_FALSE(polygon.roi.has_bbox);
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(R"({"query_path": "a.png"})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "bbox": [1, 2, 8, 9], "polygon": [[1, 2], [8, 2], [8, 9]]})"), irt::Exception);
}

TEST(DinoRegionSearchContract, InvalidRoiAndSearchSizesAreRejected)
{
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "bbox": [1, 2, 8, 9], "top_k": -1})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "bbox": [1, 2, NaN, 9]})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
        R"({"runtime": {"region_scan_block": 0}})"), irt::Exception);
}

TEST(DinoRegionSearchContract, MalformedProfileValuesUseInvalidArgument)
{
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
                     R"({"model": {"encoder_edge": "invalid"}})"),
                 irt::Exception);
}

TEST(DinoRegionSearchContract, UnsupportedProfileEnumsAreRejected)
{
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
                     R"({"fine_match": {"consistency_mode": "unsupported"}})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
                     R"({"runtime": {"model_precision": "int8"}})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
                     R"({"runtime": {"scan_backend": "unsupported"}})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
                     R"({"runtime": {"scan_backend": "auto"}})"), irt::Exception);
}
TEST(DinoRegionSearchContract, DecisionThresholdCanBeConfiguredBeforeEnabling)
{
    auto config = irt::features::dinoConfigFromJson(R"({"decision": {"decision_threshold": 0.73}})");
    EXPECT_DOUBLE_EQ(config.decision.decision_threshold, 0.73);
    config.decision.enable_decision_threshold = true;
    EXPECT_NO_THROW(config.validate());

    config = irt::features::dinoConfigFromJson(R"({"decision": {"decision_threshold": 1.2}})");
    config.decision.enable_decision_threshold = true;
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(DinoRegionSearchContract, InputRequiresJsonSyntax)
{
    EXPECT_THROW((void)irt::features::dinoConfigFromJson("runtime: {scan_backend: cpu}"), irt::Exception);
}

TEST(DinoRegionSearchContract, ConfigGroupsMustBeMappings)
{
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(R"({"runtime": null})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(R"({"decision": []})"), irt::Exception);
}

TEST(DinoRegionSearchContract, ResponseIncludesCandidatesTimingsAndDiagnostics)
{
    irt::features::DinoSearchResponse response;
    response.request_id = "request-1";
    response.status = irt::features::DinoSearchStatus::Completed;
    response.decision = irt::features::DinoSearchDecision::RankedOnly;
    response.completed_candidates = 2;
    response.total_candidates = 3;
    response.region_candidates.push_back({1001,
                                          irt::features::DinoSearchRect{1.0F, 2.0F, 3.0F, 4.0F}});
    response.timings.wall_ms = 12.5;
    response.diagnostics.scanned_region_descriptors = 7;
    response.diagnostics.similarity_backend = "cpu";
    const auto node = irt::internal::json::parseJsonString(irt::features::dinoSearchResponseToJson(response), "response");

    EXPECT_STREQ(node["status"].GetString(), "completed");
    EXPECT_STREQ(node["decision"].GetString(), "ranked_only");
    EXPECT_EQ(node["region_candidates"].Size(), 1U);
    EXPECT_EQ(node["region_candidates"][0]["image_id"].GetInt64(), 1001);
    EXPECT_DOUBLE_EQ(node["timings"]["wall_ms"].GetDouble(), 12.5);
    EXPECT_EQ(node["diagnostics"]["scanned_region_descriptors"].GetUint64(), 7U);
    EXPECT_STREQ(node["diagnostics"]["similarity_backend"].GetString(), "cpu");
}

TEST(DinoRegionSearchContract, RequestDeadlineMustBePositive)
{
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "bbox": [1, 2, 8, 9], "deadline_ms": 0})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "bbox": [1, 2, 8, 9], "deadline_ms": "invalid"})"), irt::Exception);
    EXPECT_THROW((void)irt::features::dinoSearchRequestFromJson(
        R"({"request_id": ["not-a-string"], "query_path": "a.png", "bbox": [1, 2, 8, 9]})"), irt::Exception);
}

TEST(DinoRegionSearchContract, QueryImageIdAndAllowedImageIdsAreParsed)
{
    using irt::features::dinoSearchRequestFromJson;
    EXPECT_THROW(dinoSearchRequestFromJson(
        R"({"query_path":"a.png","bbox":[1,2,8,9],"exclude":"roi"})"), irt::Exception);
    EXPECT_THROW(dinoSearchRequestFromJson(
        R"({"query_path":"a.png","bbox":[1,2,8,9],"query_image_id":1,"exclude":"unknown"})"), irt::Exception);
    const auto req = irt::features::dinoSearchRequestFromJson(
        R"({"query_path": "a.png", "query_image_id": 1001, "allowed_image_ids": [1001, 1002, 1003], "bbox": [1, 2, 8, 9]})");
    EXPECT_EQ(req.query_image_id, 1001);
    EXPECT_EQ(req.exclude, irt::features::DinoExclusion::None);
    EXPECT_EQ(dinoSearchRequestFromJson(
        R"({"query_path":"a.png","bbox":[1,2,8,9],"query_image_id":0,"exclude":"roi"})").exclude,
        irt::features::DinoExclusion::Roi);
    ASSERT_TRUE(req.allowed_image_ids.has_value());
    EXPECT_EQ(req.allowed_image_ids->size(), 3U);
    EXPECT_EQ(req.allowed_image_ids->at(0), 1001);
    EXPECT_EQ(req.allowed_image_ids->at(1), 1002);
    EXPECT_EQ(req.allowed_image_ids->at(2), 1003);
}

TEST(DinoRegionSearchContract, ScanBackendAutoIsRejectedAndExplicitRequired)
{
    EXPECT_THROW((void)irt::features::dinoConfigFromJson(
                     R"({"runtime": {"scan_backend": "auto"}})"), irt::Exception);
    auto cpu_config = irt::features::dinoConfigFromJson(R"({"runtime": {"scan_backend": "cpu"}})");
    EXPECT_EQ(cpu_config.runtime.scan_backend, irt::features::DinoScanBackend::Cpu);
    auto cuda_config = irt::features::dinoConfigFromJson(R"({"runtime": {"scan_backend": "cuda"}})");
    EXPECT_EQ(cuda_config.runtime.scan_backend, irt::features::DinoScanBackend::Cuda);
}

TEST(DinoRegionSearchContract, EncoderEdgeMustBeExplicitAndPositive)
{
    irt::features::DinoRegionSearchConfig config;
    EXPECT_GT(config.model.encoder_edge, 0);
    EXPECT_NO_THROW(config.validate());

    config.model.encoder_edge = 0;
    EXPECT_THROW(config.validate(), irt::Exception);

    config.model.encoder_edge = -1;
    EXPECT_THROW(config.validate(), irt::Exception);

    config.model.encoder_edge = 500; // not divisible by 16 (dinov3 default)
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(DinoRegionSearchPaths, IngestPopulatesImageIdentityAndFileSize)
{
    const auto root = std::filesystem::path(testing::TempDir()) / "dino_ingest_identity";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto original = root / "image.jpg";
    std::ofstream(original.string()).close();
    const auto identity = irt::features::priv::DinoImageLoader::statIdentity(42, original);
    EXPECT_EQ(identity.image_id, 42);
    EXPECT_EQ(identity.file_size, 0);
    std::filesystem::remove_all(root);
}

TEST(DinoRegionSearchIngest, LargeJpegPreservesDecodedDimensionsAndEdgePixels)
{
    const auto root = std::filesystem::path(testing::TempDir()) / "inferrt_dino_large_jpeg";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto path = root / "large.jpg";

    constexpr int width = 3060;
    constexpr int height = 4520;
    cv::Mat source(height, width, CV_8UC3, cv::Scalar(23, 87, 191));
    // Keep a substantial marker away from the border while still exercising the final decoded pixels.
    source(cv::Rect(width - 24, height - 24, 16, 16)).setTo(cv::Scalar(41, 129, 213));
    ASSERT_TRUE(cv::imwrite(path.string(), source, {cv::IMWRITE_JPEG_QUALITY, 100}));

    const auto loaded = irt::features::priv::DinoImageLoader::load(path);
    EXPECT_EQ(loaded.record.width, width);
    EXPECT_EQ(loaded.record.height, height);
    ASSERT_EQ(loaded.image.cols, width);
    ASSERT_EQ(loaded.image.rows, height);

    const cv::Vec3b edge_pixel = loaded.image.at<cv::Vec3b>(height - 16, width - 16);
    EXPECT_NEAR(edge_pixel[0], 41, 8);
    EXPECT_NEAR(edge_pixel[1], 129, 8);
    EXPECT_NEAR(edge_pixel[2], 213, 8);

    std::filesystem::remove_all(root);
}



TEST(DinoRegionSearchIndex, ViewsRetainDistinctDescriptorsAfterReopening)
{
    for (const bool quantized : {false, true})
    {
        const auto root = std::filesystem::path(testing::TempDir())
            / (quantized ? "inferrt_dino_views_int8" : "inferrt_dino_views_fp32");
        std::filesystem::remove_all(root);
        {
            irt::features::priv::DinoIndexContract contract;
            contract.coarse_dimension = 3;
            contract.quantize_int8 = quantized;
            irt::features::priv::DinoIndexWriter writer(root, contract);
            irt::features::priv::DinoImageIdentity image;
            image.image_id = 1001;
            image.width = image.height = 64;
            writer.addImage(image);
            for (int view = 0; view < 2; ++view)
            {
                const auto id = writer.addView(0, makePlan(64, 64));
                for (int row = 0; row <= view; ++row)
                {
                    irt::features::priv::DinoRegionDescriptor region;
                    region.grid_row = row;
                    region.grid_height = region.grid_width = 1;
                    region.valid_fraction = 1.0F;
                    irt::features::priv::DinoLocalLeaf local;
                    local.grid_row = local.rep_row = row;
                    local.grid_height = local.grid_width = local.member_count = 1;
                    const std::vector<float> vector = view == 0 ? std::vector<float>{1, 0, 0}
                        : std::vector<float>{0, 1, 0};
                    writer.addRegion(id, region, vector);
                    writer.addLocal(id, local, vector);
                }
            }
            writer.finish();
        }
        {
            irt::features::priv::DinoIndexReader reader(root);
            ASSERT_EQ(reader.images().size(), 1U);
            EXPECT_EQ(reader.images()[0].image_id, 1001);
            EXPECT_EQ(reader.imageIndexById(1001), 0);
            EXPECT_EQ(reader.imageIndexById(9999), -1);
            for (size_t view = 0; view < 2; ++view)
            {
                const auto region = reader.regionRange(view);
                const auto local = reader.localRange(view);
                ASSERT_EQ(region.count, view + 1);
                ASSERT_EQ(local.count, view + 1);
                std::vector<float> values;
                reader.readRegionVectors(region.begin, region.count, values);
                for (size_t row = 0; row < region.count; ++row)
                {
                    EXPECT_NEAR(values[row * 3 + view], 1.0F, 1e-5F);
                    EXPECT_EQ(reader.regionMetaAt(region.begin + row).view_id, static_cast<int>(view));
                }
                reader.readLocalVectors(local.begin, local.count, values);
                for (size_t row = 0; row < local.count; ++row)
                    EXPECT_NEAR(values[row * 3 + view], 1.0F, 1e-5F);
            }
        }
        std::filesystem::remove_all(root);
    }
}

TEST(DinoRegionSearchIndex, AbortedOrPartialReplacementPreservesPublishedIndex)
{
    using namespace irt::features::priv;
    const auto root = std::filesystem::path(testing::TempDir()) / "inferrt_dino_snapshot";
    std::filesystem::remove_all(root);
    DinoIndexContract contract;
    contract.coarse_dimension = 3;
    contract.quantize_int8 = false;
    auto add = [](DinoIndexWriter &writer, int id) {
        DinoImageIdentity image;
        image.image_id = id;
        image.width = image.height = 64;
        writer.addImage(image);
        auto view = writer.addView(0, makePlan(64, 64));
        DinoRegionDescriptor region{};
        region.grid_width = region.grid_height = 1;
        region.valid_fraction = 1;
        writer.addRegion(view, region, {1, 0, 0});
        DinoLocalLeaf local{};
        local.grid_width = local.grid_height = local.member_count = 1;
        writer.addLocal(view, local, {1, 0, 0});
    };
    {
        DinoIndexWriter first(root, contract);
        add(first, 101);
        first.finish();
    }
    {
        DinoIndexWriter cancelled(root, contract);
        add(cancelled, 102);
        EXPECT_TRUE(dinoReadIndexSummary(root).valid);
        cancelled.abort();
    }
    ASSERT_TRUE(dinoReadIndexSummary(root).valid);
    {
        DinoIndexWriter partial(root, contract);
        add(partial, 103);
        DinoImageIdentity empty;
        empty.image_id = 104;
        empty.width = empty.height = 64;
        partial.addImage(empty);
        EXPECT_THROW(partial.finish(), irt::Exception);
    }
    {
        DinoIndexReader pinned(root);
        DinoIndexWriter replacement(root, contract);
        add(replacement, 105);
        replacement.finish();
        replacement.abort();
        DinoIndexReader current(root);
        EXPECT_EQ(pinned.images().at(0).image_id, 101);
        EXPECT_EQ(current.images().at(0).image_id, 105);
        EXPECT_NE(pinned.indexPath(), current.indexPath());
        std::vector<float> data;
        pinned.readLocalVectors(0, 1, data);
        EXPECT_EQ(data, (std::vector<float>{1, 0, 0}));
    }
    std::filesystem::remove_all(root);
}

TEST(DinoRegionSearchIndex, LegacyAndUnownedFilesAreNeverCollected)
{
    using namespace irt::features;
    using namespace irt::features::priv;
    namespace fs    = std::filesystem;
    const auto root = fs::path(testing::TempDir()) / ("dino-recovery-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(root));
    const auto legacy = root / "gen-123456";
    ASSERT_TRUE(fs::create_directory(legacy));
    std::ofstream(root / "CURRENT") << legacy.filename().string();
    std::ofstream(legacy / "index.json")
        << R"({"manifest":{"model_name":"dinov3_vits16","weights_id":"legacy","encoder_edge":128,"view_overlap":0.5,"quantize_int8":true},"images":[]})";
    EXPECT_EQ(DinoRegionSearch::readIndexSummary(root).weights_id, "legacy");
    EXPECT_FALSE(fs::exists(root / "LOCK"));

    auto stage = [&](char c)
    {
        auto path = root / ("gen-dino-" + std::string(32, c));
        if (!fs::create_directory(path))
            throw std::runtime_error("Duplicate test path");
        std::ofstream(path / "LEASE");
        std::ofstream(path / "CURRENT.next") << path.filename().string();
        fs::copy_file(legacy / "index.json", path / "index.json");
        return path;
    };
    const auto abandoned = stage('a');
    const auto foreign   = stage('b');
    std::ofstream(foreign / "user.txt") << "keep";
    DinoIndexContract contract;
    contract.coarse_dimension = 3;
    auto publish              = [&]
    {
        DinoIndexWriter   writer(root, contract);
        DinoImageIdentity record;
        record.image_id = 42;
        record.width = record.height = 64;
        writer.addImage(record);
        auto                 view = writer.addView(0, makePlan(64, 64));
        DinoRegionDescriptor region{};
        region.grid_width = region.grid_height = 1;
        region.valid_fraction                  = 1;
        writer.addRegion(view, region, {1, 0, 0});
        DinoLocalLeaf local{};
        local.grid_width = local.grid_height = local.member_count = 1;
        writer.addLocal(view, local, {1, 0, 0});
        writer.finish();
        return writer.indexPath();
    };
    const auto first = publish();
    EXPECT_FALSE(fs::exists(abandoned));
    EXPECT_TRUE(fs::exists(foreign / "user.txt"));
    EXPECT_TRUE(fs::exists(foreign / "index.json"));
    const auto second = publish();
    EXPECT_TRUE(fs::exists(legacy / "index.json"));
    EXPECT_TRUE(fs::exists(first));
    EXPECT_TRUE(fs::exists(second / "PREVIOUS"));
    EXPECT_TRUE(DinoRegionSearch::readIndexSummary(root).valid);
    std::ofstream(root / "CURRENT") << foreign.filename().string();
    EXPECT_THROW(DinoRegionSearch::readIndexSummary(root), irt::Exception);
    EXPECT_THROW(publish(), irt::Exception);
    fs::remove_all(root);
}

TEST(DinoRegionSearchIndex, WriterRejectsDuplicateImageIds)
{
    const auto root = std::filesystem::path(testing::TempDir()) / "inferrt_dino_dup_ids";
    std::filesystem::remove_all(root);
    {
        irt::features::priv::DinoIndexContract contract;
        contract.coarse_dimension = 3;
        contract.quantize_int8 = false;
        irt::features::priv::DinoIndexWriter writer(root, contract);
        irt::features::priv::DinoImageIdentity image1;
        image1.image_id = 1001;
        image1.width = image1.height = 64;
        EXPECT_NO_THROW(writer.addImage(image1));

        irt::features::priv::DinoImageIdentity image2;
        image2.image_id = 1001; // duplicate
        image2.width = image2.height = 64;
        EXPECT_THROW(writer.addImage(image2), irt::Exception);
    }
    std::filesystem::remove_all(root);
}

// ---------------------------------------------------------------- 几何与坐标

TEST(DinoRegionSearchGeometry, RectAndPolygonAreasMatchAnalyticValues)
{
    const DinoRect rect{1.0, 2.0, 5.0, 7.0};
    EXPECT_NEAR(rect.area(), 20.0, 1e-9);
    // [1,5]x[2,7] 与 [4,9]x[6,9] 的交集是 [4,5]x[6,7] = 1
    EXPECT_NEAR(irt::features::priv::dinoRectIntersectionArea(rect, DinoRect{4.0, 6.0, 9.0, 9.0}), 1.0, 1e-9);

    const std::vector<DinoPoint> square{{0.0, 0.0}, {4.0, 0.0}, {4.0, 4.0}, {0.0, 4.0}};
    EXPECT_NEAR(irt::features::priv::dinoPolygonArea(square), 16.0, 1e-9);
    // 与半平面裁剪后的解析面积一致：矩形 [0,2]x[0,2] 覆盖四分之一。
    EXPECT_NEAR(irt::features::priv::dinoPolygonRectArea(square, DinoRect{0.0, 0.0, 2.0, 2.0}), 4.0, 1e-9);

    std::string message;
    const std::vector<DinoPoint> bowtie{{0.0, 0.0}, {4.0, 4.0}, {4.0, 0.0}, {0.0, 4.0}};
    EXPECT_FALSE(irt::features::priv::dinoValidatePolygon(bowtie, message));
    EXPECT_FALSE(message.empty());
    EXPECT_TRUE(irt::features::priv::dinoValidatePolygon(square, message));
}

TEST(DinoRegionSearchGeometry, RoiValidationRejectsDegenerateAndOutOfRangeInputs)
{
    irt::features::DinoSearchRoi roi;
    roi.has_bbox = true;
    roi.bbox     = irt::features::DinoSearchRect{0.0F, 0.0F, 0.0F, 10.0F};
    EXPECT_THROW((void)irt::features::priv::dinoToInternalRoi(roi, 100, 100), irt::Exception);

    roi.bbox = irt::features::DinoSearchRect{0.0F, 0.0F, 300.0F, 300.0F};
    EXPECT_THROW((void)irt::features::priv::dinoToInternalRoi(roi, 100, 100), irt::Exception);

    roi.bbox = irt::features::DinoSearchRect{-1e-5F, 0.0F, 90.0F, 90.0F};
    const auto inner = irt::features::priv::dinoToInternalRoi(roi, 100, 100);
    EXPECT_NEAR(inner.bbox.x0, 0.0, 1e-9);
}

TEST(DinoRegionSearchGeometry, CoordinateRoundTripStaysWithinTolerance)
{
    const auto plan = makePlan(1000, 700);
    // TC005：原图四角与半像素 bbox 往返误差 ≤ 1e-3 px。
    const std::vector<DinoRect> samples{
        {0.0, 0.0, 1.0, 1.0},
        {999.0, 699.0, 1000.0, 700.0},
        {10.5, 20.25, 310.75, 420.5},
    };
    for (const auto &rect : samples)
    {
        const auto input     = plan.canonical_to_input.apply(rect);
        const auto restored  = plan.input_to_canonical.apply(input);
        EXPECT_NEAR(restored.x0, rect.x0, 1e-3);
        EXPECT_NEAR(restored.y0, rect.y0, 1e-3);
        EXPECT_NEAR(restored.x1, rect.x1, 1e-3);
        EXPECT_NEAR(restored.y1, rect.y1, 1e-3);
    }

    // 单个 patch 的 canonical 覆盖必须与采样间隔一致。
    const auto patch = plan.patchRect(0, 1);
    EXPECT_NEAR(patch.x1 - patch.x0, plan.sourcePxPerPatchX(), 1e-3);
    EXPECT_NEAR(patch.x1 - patch.x0, static_cast<double>(plan.patch_size) * plan.canonicalPerInputPxX(), 1e-3);
}

TEST(DinoRegionSearchGeometry, PatchWeightsFollowAreaNotCentres)
{
    const auto plan = makePlan(512, 512);
    DinoRoi    roi;
    roi.is_polygon = false;
    roi.bbox       = DinoRect{16.0, 0.0, 32.0, 512.0}; // 正好覆盖左起第 2 个 patch 列

    const auto weights = irt::features::priv::dinoPatchRoiWeights(plan, roi);
    EXPECT_NEAR(weights[1], 1.0F, 1e-6F);
    EXPECT_NEAR(weights[0], 0.0F, 1e-6F);
    EXPECT_NEAR(weights[2], 0.0F, 1e-6F);

    // 半个 patch 的覆盖必须得到 0.5，而不是按中心点判定的 0 或 1。
    roi.bbox        = DinoRect{0.0, 0.0, 8.0, 16.0};
    const auto half = irt::features::priv::dinoPatchRoiWeights(plan, roi);
    EXPECT_NEAR(half[0], 0.5F, 1e-6F);
    EXPECT_NEAR(half[1], 0.0F, 1e-6F);
}

// ---------------------------------------------------------------- 视图规划

static irt::features::DinoRegionSearchConfig sessionConfig(const char *weights)
{
    using namespace irt::features;
    DinoRegionSearchConfig cfg;
    cfg.model.weights_file                      = weights;
    cfg.model.encoder_edge                      = 128;
    cfg.gallery_views.gallery_tile_edges        = {128};
    cfg.query_features.query_roi_target_lengths = {80};
    cfg.runtime.scan_backend                    = DinoScanBackend::Cpu;
    cfg.runtime.preprocess_backend              = irt::PreprocessBackend::CUDA;
    return cfg;
}

TEST(DinoRegionSession, RejectsStalePublishAndReclaimsOnlyIdleGenerations)
{
    using namespace irt::features;
    namespace fs        = std::filesystem;
    const auto *weights = std::getenv("INFERRT_DINO_SESSION_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires a private DINOv3 ViT-S/16 weights copy";
    const auto root = fs::path(testing::TempDir()) / ("dino-versions-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(root));
    const auto imagePath = root / "input.bmp";
    cv::Mat    frame(128, 128, CV_8UC3);
    cv::RNG(91).fill(frame, cv::RNG::UNIFORM, 0, 255);
    ASSERT_TRUE(cv::imwrite(imagePath.string(), frame));
    const auto cfg     = sessionConfig(weights);
    const auto index   = root / "index";
    auto       current = [&]
    {
        std::string name;
        std::getline(std::ifstream(index / "CURRENT", std::ios::binary), name);
        return index / name;
    };
    auto publish = [&](int id, const DinoBuildProgressCallback &progress = {})
    {
        DinoRegionSearch::build(
            std::vector<DinoImageItem>{
                {id, imagePath}
        },
            cfg, index, progress);
        return current();
    };
    const auto first = publish(1);
    fs::path   winner;
    {
        DinoRegionSearch reader(cfg);
        reader.loadIndex(index);
        const auto        query = reader.encode(frame, DinoSearchRoi{
                                                    true,
                                                    false,
                                                           {16, 16, 112, 112}
        });
        DinoSearchOptions opts;
        opts.image_resolver = [&](int64_t)
        {
            return imagePath;
        };
        auto competing = [&](const DinoBuildProgress &event)
        {
            if (event.stage == DinoBuildStage::WritingIndex)
                winner = publish(3);
        };
        EXPECT_THROW(publish(2, competing), irt::Exception);
        ASSERT_FALSE(winner.empty());
        EXPECT_EQ(current(), winner);
        const auto fourth = publish(4);
        EXPECT_TRUE(fs::exists(winner));
        EXPECT_EQ(reader.search(query, opts).results.at(0).image_id, 1);
        const auto fifth = publish(5);
        EXPECT_TRUE(fs::exists(first));
        EXPECT_FALSE(fs::exists(winner));
        EXPECT_TRUE(fs::exists(fourth));
        reader.loadIndex(index);
        EXPECT_EQ(reader.search(query, opts).results.at(0).image_id, 5);
        const auto sixth = publish(6);
        EXPECT_FALSE(fs::exists(first));
        EXPECT_FALSE(fs::exists(fourth));
        EXPECT_TRUE(fs::exists(fifth));
        for (const auto *name : {"local_vectors.i8", "region_scales.f32", "index.json"})
        {
            const auto    path  = sixth / name;
            const auto    stamp = fs::last_write_time(path);
            std::ifstream file(path, std::ios::binary);
            std::string   bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            file.close();
            ASSERT_FALSE(bytes.empty());
            auto changed = bytes;
            if (std::string_view(name) == "index.json")
            {
                const auto key = changed.find("\"image_id\"");
                ASSERT_NE(key, std::string::npos);
                changed.at(changed.find('6', key)) = '9';
            }
            else
                changed.front() ^= 1;
            std::ofstream(path, std::ios::binary) << changed;
            fs::last_write_time(path, stamp);
            EXPECT_TRUE(DinoRegionSearch::readIndexSummary(index).valid);
            EXPECT_THROW(reader.loadIndex(index), irt::Exception) << name;
            EXPECT_EQ(reader.search(query, opts).results.at(0).image_id, 5);
            std::ofstream(path, std::ios::binary) << bytes;
        }
        ASSERT_TRUE(fs::remove(sixth / "checksums.json"));
        EXPECT_THROW(reader.loadIndex(index), irt::Exception);
        ASSERT_TRUE(fs::remove(index / "CURRENT"));
        EXPECT_THROW(DinoRegionSearch::readIndexSummary(index), irt::Exception);
        EXPECT_THROW(publish(7), irt::Exception);
        EXPECT_EQ(reader.search(query, opts).results.at(0).image_id, 5);
    }
    fs::remove_all(root);
}

TEST(DinoRegionSession, OwnedQuerySurvivesEncoderAndPinsGalleryBeforeCallbacks)
{
    using namespace irt::features;
    const auto *weights = std::getenv("INFERRT_DINO_SESSION_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires a private DINOv3 ViT-S/16 weights copy";
    namespace fs    = std::filesystem;
    const auto root = fs::path(testing::TempDir()) / ("dino-query-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(root));
    const auto cfg = sessionConfig(weights);
    cv::Mat frame(128, 128, CV_8UC3);
    cv::RNG(81).fill(frame, cv::RNG::UNIFORM, 0, 255);
    const auto source = root / "gallery.bmp";
    ASSERT_TRUE(cv::imwrite(source.string(), frame));
    DinoSearchRoi roi;
    roi.has_bbox = true;
    roi.bbox     = {16, 16, 112, 112};
    for (int id : {11, 22})
        DinoRegionSearch::build(
            std::vector<DinoImageItem>{
                {id, source}
        },
            cfg, root / std::to_string(id));
    const auto query = [&]
    {
        DinoRegionSearch encoder(cfg);
        auto             owned = encoder.encode(frame, roi);
        frame.setTo(0);
        return owned;
    }();
    frame.release();
    DinoSearchOptions options;
    options.top_k          = 1;
    options.image_resolver = [&](int64_t)
    {
        return source;
    };
    {
        DinoRegionSearch session(cfg);
        session.loadIndex(root / "11");
        DinoSearchRequest req;
        req.query_path      = source;
        req.roi             = roi;
        req.image_resolver  = options.image_resolver;
        req.top_k           = 1;
        const auto baseline = session.search(req);
        ASSERT_EQ(baseline.status, DinoSearchStatus::Completed);
        ASSERT_EQ(baseline.results.size(), 1U);
        bool switched = false;
        auto first    = session.search(query, options,
                                       [&](const DinoSearchProgress &p)
                                       {
                                        EXPECT_NE(p.stage, DinoSearchStage::QueryExtract);
                                        if (!switched)
                                        {
                                            switched = true;
                                            session.loadIndex(root / "22");
                                            EXPECT_EQ(session.search(query, options).results.at(0).image_id, 22);
                                        }
                                    });
        ASSERT_TRUE(switched);
        ASSERT_EQ(first.results.size(), 1U);
        EXPECT_EQ(first.results[0].image_id, 11);
        EXPECT_EQ(first.results[0].score, baseline.results[0].score);
        EXPECT_EQ(first.timings.query_extract_ms, 0);
        EXPECT_GT(first.diagnostics.cache_hits, 0U);
        EXPECT_LT(first.diagnostics.model_forwards, baseline.diagnostics.model_forwards);
        EXPECT_THROW(session.loadIndex(root / "missing"), irt::Exception);
        EXPECT_EQ(session.search(query, options).results.at(0).image_id, 22);
        session.loadIndex(root / "11");
        const auto cold = session.search(query, options);
        EXPECT_EQ(cold.results.at(0).image_id, 11);
        EXPECT_EQ(cold.diagnostics.cache_hits, baseline.diagnostics.cache_hits);
        options.allowed_image_ids = std::vector<int64_t>{22};
        EXPECT_TRUE(session.search(query, options).results.empty());
        options.allowed_image_ids.reset();
        bool                 cancel = false;
        DinoOperationControl control{[&]
                                     {
                                         return cancel;
                                     }};
        const auto cancelled = session.search(
            query, options,
            [&](const DinoSearchProgress &p)
            {
                if (p.stage == DinoSearchStage::FineMatch)
                    cancel = true;
            },
            control);
        EXPECT_EQ(cancelled.status, DinoSearchStatus::Cancelled);
        EXPECT_EQ(cancelled.decision, DinoSearchDecision::Incomplete);
        EXPECT_EQ(session.search(query, options).status, DinoSearchStatus::Completed);
        req.deadline_ms   = 10;
        bool first_poll   = true;
        control.cancelled = [&]
        {
            if (first_poll)
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            first_poll = false;
            return false;
        };
        const auto timed = DinoRegionSearch::search(root / "11", req, cfg, {}, control);
        EXPECT_EQ(timed.status, DinoSearchStatus::TimedOut);
        EXPECT_EQ(timed.decision, DinoSearchDecision::Incomplete);
        EXPECT_GE(timed.timings.wall_ms, 20.0);
        EXPECT_EQ(timed.diagnostics.model_forwards, 0U);
        auto other                             = cfg;
        other.query_features.query_local_cells = cfg.query_features.query_local_cells == 4 ? 3 : 4;
        DinoRegionSearch incompatible(other);
        incompatible.loadIndex(root / "11");
        EXPECT_THROW(incompatible.search(query, options), irt::Exception);

        EXPECT_FALSE(DinoRegionSearch::needsRebuild(root / "11", cfg));
        auto changed               = cfg;
        changed.model.weights_file = source;
        EXPECT_TRUE(DinoRegionSearch::needsRebuild(root / "11", changed));
        const auto stamp = fs::last_write_time(source);
        const auto bytes = fs::file_size(source);
        ASSERT_TRUE(cv::imwrite(source.string(), cv::Mat(128, 128, CV_8UC3, cv::Scalar(50, 80, 100))));
        ASSERT_EQ(fs::file_size(source), bytes);
        fs::last_write_time(source, stamp);
        const auto stale = session.search(query, options);
        EXPECT_EQ(stale.status, DinoSearchStatus::Incomplete);
        EXPECT_TRUE(stale.results.empty());
    }
    fs::remove_all(root);
}

TEST(DinoRegionSearchViews, ReusedFrameStorageUploadsNewPixelsOnNextExtract)
{
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 weights";
    irt::features::DinoRegionSearchConfig config;
    config.model.weights_file         = weights;
    config.runtime.preprocess_backend = irt::PreprocessBackend::CUDA;
    irt::features::priv::DinoBackbone backbone(config);
    const int                         edge = backbone.encoderEdge();
    DinoViewPlanner                   planner(backbone.patchSize(), edge, 0.25, {edge}, {128.0});
    cv::Mat                           frame(edge, edge, CV_8UC3, cv::Scalar(12, 63, 220));
    auto                              plan = planner.makePlan({0, 0, double(edge), double(edge)}, edge, edge, true, 0);
    auto                              spec = irt::features::priv::dinoViewPreprocessSpec(edge, backbone.patchSize());
    spec.backend                           = config.runtime.preprocess_backend;
    auto extract                           = [&](const cv::Mat &im)
    {
        return backbone.extract({irt::features::priv::dinoRenderView(im, plan, spec)}).front().tokens;
    };
    const auto first = extract(frame);
    frame.setTo(cv::Scalar(223, 103, 7));
    const auto changed = extract(frame), fresh = extract(frame.clone());
    EXPECT_NE(first, changed);
    EXPECT_EQ(changed, fresh);
}

TEST(DinoRegionSearchViews, HalfPixelOffsetsStayInsideCanvas)
{
    DinoViewPlanner planner(16, 512, 0.25, {512}, {128.0});
    auto            plan  = planner.makePlan({0, 0, 512, 512}, 512, 512, true, 0);
    plan.valid_input_rect = {100.5, 50.5, 512., 512.};
    cv::Mat image(512, 512, CV_8UC3, cv::Scalar(10, 20, 30));
    auto    spec      = irt::features::priv::dinoViewPreprocessSpec(512, 16);
    spec.backend      = irt::PreprocessBackend::CUDA;
    const auto raster = irt::features::priv::dinoRenderView(image, plan, spec);
    EXPECT_EQ(raster.content, cv::Rect(101, 51, 411, 461));
    irt::model::ImagePreprocessor stage;
    stage.upload(image, nullptr);
    irt::model::DeviceBuffer output;
    output.resize(512 * 512 * 3);
    stage.renderView(raster.roi, raster.content, spec, nullptr, 1.f, static_cast<float *>(output.data()),
                     output.size());
    std::vector<float> device(output.size());
    ASSERT_EQ(cudaMemcpy(device.data(), output.data(), output.sizeBytes(), cudaMemcpyDeviceToHost), cudaSuccess);
    spec.backend   = irt::PreprocessBackend::CPU;
    const auto cpu = irt::features::priv::dinoRenderView(image, plan, spec);
    ASSERT_EQ(cpu.chw.size(), device.size());
    EXPECT_LE(cv::norm(cpu.chw, device, cv::NORM_INF), 1e-5);
}

TEST(DinoRegionSearchViews, GalleryViewsCoverEveryRealPixel)
{
    const int       width  = 1001;
    const int       height = 513; // TC011：非整除、非 2 次幂边长
    DinoViewPlanner planner(16, 512, 0.25, {512, 1024, 2048}, {128.0, 256.0, 448.0});
    const auto      plans = planner.planGalleryViews(width, height);
    ASSERT_FALSE(plans.empty());

    std::vector<int> covered(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
    for (const auto &plan : plans)
    {
        const auto rect = DinoRect::intersect(plan.source_rect, DinoRect{0.0, 0.0, static_cast<double>(width),
                                                                        static_cast<double>(height)});
        for (int y = static_cast<int>(rect.y0); y < static_cast<int>(rect.y1); ++y)
        {
            for (int x = static_cast<int>(rect.x0); x < static_cast<int>(rect.x1); ++x)
            {
                ++covered[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
            }
        }
    }
    EXPECT_EQ(std::count(covered.begin(), covered.end(), 0), 0);

    // 整图视图必须是第一个，且同一源区域不重复登记。
    EXPECT_TRUE(plans.front().is_full_view);
    std::vector<std::string> keys;
    for (const auto &plan : plans)
    {
        keys.push_back(std::to_string(static_cast<long long>(plan.source_rect.x0)) + ":"
                       + std::to_string(static_cast<long long>(plan.source_rect.y0)) + ":"
                       + std::to_string(static_cast<long long>(plan.source_rect.x1)) + ":"
                       + std::to_string(static_cast<long long>(plan.source_rect.y1)));
    }
    std::sort(keys.begin(), keys.end());
    EXPECT_EQ(std::adjacent_find(keys.begin(), keys.end()), keys.end());
}

TEST(DinoRegionSearchViews, QueryViewsPlaceRoiAtDistinctTargetLengths)
{
    DinoViewPlanner planner(16, 512, 0.25, {512}, {128.0, 256.0, 448.0});
    DinoRoi         roi;
    roi.is_polygon = false;
    roi.bbox       = DinoRect{200.0, 150.0, 480.0, 430.0};

    const auto plans = planner.planQueryViews(roi, 1000, 800);
    ASSERT_GE(plans.size(), 2U);
    for (const auto &plan : plans)
    {
        // ROI 必须完整落在上下文视图内，padding 不参与描述。
        const auto roi_in_input = plan.canonical_to_input.apply(roi.bbox);
        EXPECT_GE(roi_in_input.x0, -1e-6);
        EXPECT_GE(roi_in_input.y0, -1e-6);
        EXPECT_LE(roi_in_input.x1, plan.input_width + 1e-6);
        EXPECT_LE(roi_in_input.y1, plan.input_height + 1e-6);
    }
    EXPECT_TRUE(plans[0].source_rect.width() > plans.back().source_rect.width());
}

TEST(DinoRegionSearchViews, PaddingPatchesAreNotValidArea)
{
    // 上下文方框超出原图时，越界部分不能计入有效面积。
    DinoViewPlanner planner(16, 512, 0.25, {512}, {64.0});
    DinoRoi         roi;
    roi.is_polygon = false;
    roi.bbox       = DinoRect{5.0, 5.0, 200.0, 200.0};
    const auto plans = planner.planQueryViews(roi, 400, 300);
    ASSERT_FALSE(plans.empty());

    const auto area = irt::features::priv::dinoPatchValidArea(plans.front());
    const auto sum  = std::accumulate(area.begin(), area.end(), 0.0F);
    EXPECT_GT(sum, 0.0F);
    EXPECT_LT(sum, static_cast<float>(plans.front().patchCount()));
}

// ---------------------------------------------------------------- 描述与压缩

TEST(DinoRegionSearchDescriptors, PooledWindowMatchesAreaWeightedReference)
{
    const auto plan = makePlan(512, 512);
    auto       grid = makeGrid(plan.grid_height, plan.grid_width, 4, plan);
    // 让部分 patch 无效，验证池化只计入有效面积。
    grid.valid_area[0] = 0.0F;
    grid.valid_area[1] = 0.5F;

    irt::features::priv::DinoRegionWindowConfig window;
    window.ratios             = {0.5};
    window.stride_ratio       = 0.5;
    window.min_valid_fraction = 0.0;

    const auto descriptors = irt::features::priv::dinoEnumerateRegionWindows(grid, window, 0);
    ASSERT_FALSE(descriptors.empty());
    const auto &descriptor = descriptors.front();
    const auto  pooled     = irt::features::priv::dinoPoolRegionWindow(grid, descriptor);

    // 参考实现：逐 patch 面积加权求和后归一化。
    std::vector<double> reference(static_cast<size_t>(grid.channels), 0.0);
    double              weight_sum = 0.0;
    for (int row = descriptor.grid_row; row < descriptor.grid_row + descriptor.grid_height; ++row)
    {
        for (int col = descriptor.grid_col; col < descriptor.grid_col + descriptor.grid_width; ++col)
        {
            const auto   index  = static_cast<size_t>(row) * static_cast<size_t>(plan.grid_width) + static_cast<size_t>(col);
            const float  weight = grid.valid_area[index];
            const float *token  = grid.token(row, col);
            for (int channel = 0; channel < grid.channels; ++channel)
            {
                reference[static_cast<size_t>(channel)] += static_cast<double>(token[channel]) * weight;
            }
            weight_sum += weight;
        }
    }
    double norm = 0.0;
    for (auto &value : reference)
    {
        value /= weight_sum;
        norm += value * value;
    }
    norm = std::sqrt(norm);
    ASSERT_EQ(pooled.size(), reference.size());
    for (size_t channel = 0; channel < pooled.size(); ++channel)
    {
        EXPECT_NEAR(pooled[channel], reference[channel] / norm, 1e-5);
    }
}

TEST(DinoRegionSearchDescriptors, MergeRespectsRadiusAndLeafLimitAndDropsNothing)
{
    const auto plan = makePlan(512, 512);
    const auto grid = makeGrid(plan.grid_height, plan.grid_width, 4, plan);

    irt::features::priv::DinoDescriptorBuildConfig config;
    config.window.ratios             = {1.0};
    config.window.stride_ratio       = 0.5;
    config.window.min_valid_fraction = 0.0;
    config.merge_enabled             = true;
    config.merge_epsilon             = 0.10;
    config.max_leaf_side_patches     = 4;

    const auto descriptors = irt::features::priv::dinoBuildViewDescriptors(0, grid, config);
    EXPECT_EQ(descriptors.stats.original_patch_count, static_cast<uint64_t>(grid.plan.patchCount()));
    EXPECT_EQ(descriptors.stats.valid_patch_count, static_cast<uint64_t>(grid.plan.patchCount()));

    // 每个叶节点必须覆盖连续矩形，且覆盖的 patch 总数等于有效 patch 数（不丢证据）。
    std::vector<int> coverage(static_cast<size_t>(grid.plan.patchCount()), 0);
    for (const auto &leaf : descriptors.local_meta)
    {
        EXPECT_GE(leaf.grid_height, 1);
        EXPECT_GE(leaf.grid_width, 1);
        EXPECT_LE(leaf.grid_height, config.max_leaf_side_patches);
        EXPECT_LE(leaf.grid_width, config.max_leaf_side_patches);
        for (int row = leaf.grid_row; row < leaf.grid_row + leaf.grid_height; ++row)
        {
            for (int col = leaf.grid_col; col < leaf.grid_col + leaf.grid_width; ++col)
            {
                ++coverage[static_cast<size_t>(row) * static_cast<size_t>(plan.grid_width) + static_cast<size_t>(col)];
            }
        }
    }
    EXPECT_EQ(std::count(coverage.begin(), coverage.end(), 0), 0);
    EXPECT_EQ(std::count_if(coverage.begin(), coverage.end(), [](const int value) { return value > 1; }), 0);
}

TEST(DinoRegionSearchDescriptors, MergeNeverLosesAnOutlierFeature)
{
    // TC016：在同质区域中插入一个远离特征，该特征不能被合并吞掉。
    const auto   plan = makePlan(512, 512);
    auto         grid = makeGrid(plan.grid_height, plan.grid_width, 4, plan);
    const size_t outlier_index = 5U * static_cast<size_t>(plan.grid_width) + 5U;
    auto        *outlier = grid.tokens.data() + outlier_index * static_cast<size_t>(grid.channels);
    outlier[0]           = 0.0F;
    outlier[1]           = 1.0F;
    irt::features::priv::dinoNormalizeVector(outlier, static_cast<size_t>(grid.channels));

    irt::features::priv::DinoDescriptorBuildConfig config;
    config.window.ratios             = {1.0};
    config.window.min_valid_fraction = 0.0;
    config.merge_enabled             = true;
    config.merge_epsilon             = 0.10;
    config.max_leaf_side_patches     = 4;

    const auto descriptors = irt::features::priv::dinoBuildViewDescriptors(0, grid, config);

    bool found = false;
    for (const auto &leaf : descriptors.local_meta)
    {
        EXPECT_LE(leaf.radius, static_cast<float>(config.merge_epsilon) + 1e-6F);
        if (leaf.member_count == 1 && leaf.grid_row == 5 && leaf.grid_col == 5)
        {
            found = true;
        }
    }
    EXPECT_TRUE(found) << "outlier patch must stay as its own leaf";
}

TEST(DinoRegionSearchDescriptors, UnmergedBaselineKeepsEveryValidPatch)
{
    const auto plan = makePlan(512, 512);
    auto       grid = makeGrid(plan.grid_height, plan.grid_width, 4, plan);
    grid.valid_area[3] = 0.0F;

    irt::features::priv::DinoDescriptorBuildConfig config;
    config.window.ratios             = {1.0};
    config.window.min_valid_fraction = 0.0;
    config.merge_enabled             = false;

    const auto descriptors = irt::features::priv::dinoBuildViewDescriptors(0, grid, config);
    EXPECT_EQ(descriptors.local_meta.size(), static_cast<size_t>(grid.plan.patchCount() - 1));
    for (const auto &leaf : descriptors.local_meta)
    {
        EXPECT_EQ(leaf.member_count, 1);
        EXPECT_EQ(leaf.radius, 0.0F);
    }
}

TEST(DinoRegionSearchDescriptors, Int8RoundTripHonoursTheErrorBound)
{
    std::vector<float> values{0.3F, -0.9F, 0.15F, 0.0F, 0.25F, -0.05F};
    ASSERT_TRUE(irt::features::priv::dinoNormalizeVector(values.data(), values.size()));

    const auto quantized = irt::features::priv::dinoQuantizeInt8(values.data(), values.size());
    EXPECT_GT(quantized.scale, 0.0F);
    ASSERT_EQ(quantized.codes.size(), values.size());

    std::vector<float> restored(values.size());
    irt::features::priv::dinoDequantizeInt8(quantized, restored.data());
    float norm = 0.0F;
    for (const auto value : restored)
    {
        norm += value * value;
    }
    EXPECT_NEAR(norm, 1.0F, 1e-4F);

    const auto delta = irt::features::priv::dinoQuantizationDelta(values.data(), quantized);
    EXPECT_LT(delta, 0.02F);

    // TC020：单条特征的点积误差不超过 radius + delta。
    const float        radius = 0.05F;
    std::vector<float> query(values.size());
    query[0] = 1.0F;
    float dot_original = 0.0F;
    float dot_restored = 0.0F;
    for (size_t index = 0; index < values.size(); ++index)
    {
        dot_original += query[index] * values[index];
        dot_restored += query[index] * restored[index];
    }
    EXPECT_LE(std::abs(dot_original - dot_restored), radius + delta + 1e-5F);
}

TEST(DinoRegionSearchDescriptors, Int8RejectsDegenerateInput)
{
    std::vector<float> zeros(8, 0.0F);
    EXPECT_THROW((void)irt::features::priv::dinoQuantizeInt8(zeros.data(), zeros.size()), irt::Exception);
}

// ---------------------------------------------------------------- 扫描与融合

TEST(DinoRegionSearchPaths, NonAsciiPathSurvivesTheUtf8ContractRoundTrip)
{
    // 契约路径统一 UTF-8，Windows 文件路径通过公共转换入口还原。
    const std::string utf8 = "D:/数据集/擦花20180830164545对照样本.jpg";
    const auto        path = irt::features::priv::dinoPathFromUtf8(utf8);

    EXPECT_EQ(irt::features::priv::dinoPathToUtf8(path), utf8);
    EXPECT_EQ(irt::features::priv::dinoPathToUtf8(path.filename()), utf8.substr(utf8.rfind('/') + 1));

    const auto request = irt::features::dinoSearchRequestFromJson(
        R"({"query_path":")" + utf8 + R"(","bbox":[0,0,10,10]})");
    EXPECT_EQ(irt::features::priv::dinoPathToUtf8(request.query_path), utf8);
}

TEST(DinoRegionSearchScan, SimilarityReductionMatchesThePerTokenMaximum)
{
    // 参考定义：每个查询 token 在所有描述子上的最大值；描述子数与 token 数都取
    // 非 4 的倍数，覆盖向量内核的描述子展开尾部与查询 token 尾部。
    const int    dimension     = 24;
    const size_t descriptor_count = 11U;
    const int    token_count   = 3;

    std::vector<float>      descriptors(descriptor_count * dimension);
    std::vector<float>      tokens(token_count * dimension);
    for (size_t index = 0; index < descriptors.size(); ++index)
    {
        descriptors[index] = static_cast<float>(std::sin(static_cast<double>(index) * 0.31));
    }
    for (size_t index = 0; index < tokens.size(); ++index)
    {
        tokens[index] = static_cast<float>(std::cos(static_cast<double>(index) * 0.17));
    }

    // token 0/2 共享同一个归约槽位，token 1 独占一槽，验证按槽位取最大而不是按 token。
    const std::vector<int> slot_of_token{0, 5, 0};
    std::vector<float>     maxima(6, -std::numeric_limits<float>::infinity());
    irt::features::priv::dinoAccumulateSimilarityMaxima(descriptors.data(), descriptor_count, tokens.data(),
                                                       token_count, dimension, slot_of_token.data(), maxima.data());

    std::vector<float> reference(6, -std::numeric_limits<float>::infinity());
    for (int token = 0; token < token_count; ++token)
    {
        for (size_t descriptor = 0; descriptor < descriptor_count; ++descriptor)
        {
            float score = 0.0F;
            for (int channel = 0; channel < dimension; ++channel)
            {
                score += descriptors[descriptor * dimension + channel] * tokens[token * dimension + channel];
            }
            const int slot = slot_of_token[static_cast<size_t>(token)];
            reference[static_cast<size_t>(slot)] = std::max(reference[static_cast<size_t>(slot)], score);
        }
    }

    for (size_t slot = 0; slot < reference.size(); ++slot)
    {
        if (reference[slot] == -std::numeric_limits<float>::infinity())
        {
            EXPECT_EQ(maxima[slot], reference[slot]) << "slot " << slot;
            continue;
        }
        EXPECT_NEAR(maxima[slot], reference[slot], 1e-5F) << "slot " << slot;
    }
}

TEST(DinoRegionSearchScan, CompactReductionMatchesAcrossBackends)
{
    // T13 契约：紧凑块（INT8 码 + 还原因子）在 CPU 与 CUDA 归约后给出与
    // FP32 参考相同的逐 token 最大值；各实现只允许改变浮点累加顺序。
    const int    dimension        = 384;
    const size_t descriptor_count = 5000U;
    const int    token_count      = 5;

    std::vector<int8_t> codes(descriptor_count * dimension);
    std::vector<float> factors(descriptor_count);
    std::vector<float> tokens(token_count * dimension);
    for (size_t index = 0; index < codes.size(); ++index)
    {
        codes[index] = static_cast<int8_t>((index * 37U + 11U) % 251U - 125U);
    }
    for (size_t index = 0; index < factors.size(); ++index)
    {
        factors[index] = 0.001F + 0.002F * static_cast<float>(index % 7U);
    }
    for (size_t index = 0; index < tokens.size(); ++index)
    {
        tokens[index] = static_cast<float>(std::cos(static_cast<double>(index) * 0.13));
    }

    const std::vector<int> identity_slots{0, 1, 2, 3, 4};
    std::vector<float>      restored(descriptor_count * dimension);
    for (size_t descriptor = 0; descriptor < descriptor_count; ++descriptor)
    {
        for (int channel = 0; channel < dimension; ++channel)
        {
            restored[descriptor * dimension + channel]
                = static_cast<float>(codes[descriptor * dimension + channel]) * factors[descriptor];
        }
    }
    std::vector<float> reference(token_count, -std::numeric_limits<float>::infinity());
    irt::features::priv::dinoAccumulateSimilarityMaxima(restored.data(), descriptor_count, tokens.data(),
                                                        token_count, dimension, identity_slots.data(),
                                                        reference.data());

    irt::features::priv::DinoCompactBlock block{};
    block.codes     = codes.data();
    block.factors   = factors.data();
    block.count     = descriptor_count;
    block.dimension = static_cast<size_t>(dimension);

    const auto runReducer = [&](const irt::features::priv::DinoSimilarityBackend backend)
    {
        std::vector<float> maxima(token_count, -std::numeric_limits<float>::infinity());
        irt::features::priv::DinoSimilarityReducer reducer(backend, dimension);
        const auto reduce_chunk = [&](const irt::features::priv::DinoCompactBlock &chunk)
        {
            const size_t view_offset = 0U;
            const size_t view_count  = chunk.count;
            std::vector<float> chunk_max(token_count, -std::numeric_limits<float>::infinity());
            reducer.reduceViewGroup(chunk, &view_offset, &view_count, 1U, tokens.data(), token_count,
                                    chunk_max.data());
            for (int token = 0; token < token_count; ++token)
            {
                maxima[static_cast<size_t>(token)]
                    = std::max(maxima[static_cast<size_t>(token)], chunk_max[static_cast<size_t>(token)]);
            }
        };

        // 分两块归约，覆盖 block 边界与多次调用的最大值合并。
        irt::features::priv::DinoCompactBlock first  = block;
        irt::features::priv::DinoCompactBlock second = block;
        first.count       = 3100U;
        second.codes     = block.codes + first.count * block.dimension;
        second.factors   = block.factors + first.count;
        second.count      = descriptor_count - first.count;
        reduce_chunk(first);
        reduce_chunk(second);
        return maxima;
    };

    const auto cpu_maxima = runReducer(irt::features::priv::DinoSimilarityBackend::Cpu);
    for (size_t token = 0; token < reference.size(); ++token)
    {
        EXPECT_NEAR(cpu_maxima[token], reference[token], 1e-4F) << "cpu token " << token;
    }

    if (irt::features::priv::dinoCudaSimilarityAvailable())
    {
        const auto cuda_maxima = runReducer(irt::features::priv::DinoSimilarityBackend::Cuda);
        for (size_t token = 0; token < reference.size(); ++token)
        {
            EXPECT_NEAR(cuda_maxima[token], reference[token], 1e-4F) << "cuda token " << token;
        }
    }
    else
    {
        GTEST_SKIP() << "No CUDA device available for the similarity kernel";
    }
}

TEST(DinoRegionSearchScan, CompactRegionScoresMatchTheRestoredDotProducts)
{
    const int    dimension           = 31;
    const size_t descriptor_count    = 37U;
    const int    query_view_count    = 3;
    std::vector<int8_t> codes(descriptor_count * dimension);
    std::vector<float> factors(descriptor_count);
    std::vector<float> roi_vectors(static_cast<size_t>(query_view_count) * dimension);
    for (size_t index = 0; index < codes.size(); ++index)
    {
        codes[index] = static_cast<int8_t>((index * 19U + 7U) % 127U - 63U);
    }
    for (size_t index = 0; index < factors.size(); ++index)
    {
        factors[index] = 0.002F + 0.001F * static_cast<float>(index % 5U);
    }
    for (size_t index = 0; index < roi_vectors.size(); ++index)
    {
        roi_vectors[index] = static_cast<float>(std::sin(static_cast<double>(index) * 0.21));
    }

    std::vector<float> reference(descriptor_count * static_cast<size_t>(query_view_count));
    for (size_t descriptor = 0; descriptor < descriptor_count; ++descriptor)
    {
        for (int query_view = 0; query_view < query_view_count; ++query_view)
        {
            float score = 0.0F;
            for (int channel = 0; channel < dimension; ++channel)
            {
                score += static_cast<float>(codes[descriptor * dimension + channel]) * factors[descriptor]
                       * roi_vectors[static_cast<size_t>(query_view) * dimension + channel];
            }
            reference[descriptor * static_cast<size_t>(query_view_count) + query_view] = score;
        }
    }

    irt::features::priv::DinoCompactBlock block{codes.data(), factors.data(), descriptor_count,
                                                static_cast<size_t>(dimension)};
    const auto runReducer = [&](const irt::features::priv::DinoSimilarityBackend backend)
    {
        std::vector<float> actual(reference.size(), 0.0F);
        irt::features::priv::DinoSimilarityReducer reducer(backend, dimension);
        reducer.reduceRegionScores(block, roi_vectors.data(), query_view_count, actual.data());
        return actual;
    };

    const auto cpu_scores = runReducer(irt::features::priv::DinoSimilarityBackend::Cpu);
    for (size_t index = 0; index < reference.size(); ++index)
    {
        EXPECT_NEAR(cpu_scores[index], reference[index], 1e-5F) << "cpu score " << index;
    }
    if (irt::features::priv::dinoCudaSimilarityAvailable())
    {
        const auto cuda_scores = runReducer(irt::features::priv::DinoSimilarityBackend::Cuda);
        for (size_t index = 0; index < reference.size(); ++index)
        {
            EXPECT_NEAR(cuda_scores[index], reference[index], 1e-4F) << "cuda score " << index;
        }
    }
}

TEST(DinoRegionSearchScan, CompactReductionHonoursMultipleViewRanges)
{
    const int    dimension        = 17;
    const int    token_count      = 3;
    const size_t descriptor_count = 9U;
    std::vector<int8_t> codes(descriptor_count * dimension);
    std::vector<float> factors(descriptor_count, 0.01F);
    std::vector<float> tokens(static_cast<size_t>(token_count) * dimension);
    for (size_t index = 0; index < codes.size(); ++index)
    {
        codes[index] = static_cast<int8_t>((index * 23U + 5U) % 127U - 63U);
    }
    for (size_t index = 0; index < tokens.size(); ++index)
    {
        tokens[index] = static_cast<float>(std::cos(static_cast<double>(index) * 0.17));
    }
    const std::vector<size_t> offsets{0U, 4U, 7U};
    const std::vector<size_t> counts{4U, 3U, 2U};
    std::vector<float> reference(counts.size() * static_cast<size_t>(token_count),
                                 -std::numeric_limits<float>::infinity());
    for (size_t view = 0; view < counts.size(); ++view)
    {
        for (size_t descriptor = offsets[view]; descriptor < offsets[view] + counts[view]; ++descriptor)
        {
            for (int token = 0; token < token_count; ++token)
            {
                float score = 0.0F;
                for (int channel = 0; channel < dimension; ++channel)
                {
                    score += static_cast<float>(codes[descriptor * dimension + channel]) * factors[descriptor]
                           * tokens[static_cast<size_t>(token) * dimension + channel];
                }
                auto &best = reference[view * static_cast<size_t>(token_count) + static_cast<size_t>(token)];
                best = std::max(best, score);
            }
        }
    }

    irt::features::priv::DinoCompactBlock block{codes.data(), factors.data(), descriptor_count,
                                                static_cast<size_t>(dimension)};
    const auto runReducer = [&](const irt::features::priv::DinoSimilarityBackend backend)
    {
        std::vector<float> actual(reference.size(), -std::numeric_limits<float>::infinity());
        irt::features::priv::DinoSimilarityReducer reducer(backend, dimension);
        reducer.reduceViewGroup(block, offsets.data(), counts.data(), counts.size(), tokens.data(), token_count,
                                actual.data());
        return actual;
    };
    const auto cpu_actual = runReducer(irt::features::priv::DinoSimilarityBackend::Cpu);
    for (size_t index = 0; index < reference.size(); ++index)
    {
        EXPECT_NEAR(cpu_actual[index], reference[index], 1e-5F) << "cpu result " << index;
    }
    if (irt::features::priv::dinoCudaSimilarityAvailable())
    {
        const auto cuda_actual = runReducer(irt::features::priv::DinoSimilarityBackend::Cuda);
        for (size_t index = 0; index < reference.size(); ++index)
        {
            EXPECT_NEAR(cuda_actual[index], reference[index], 1e-4F) << "cuda result " << index;
        }
    }
}

TEST(DinoRegionSearchFusion, TopKIsIndependentOfBlockSize)
{
    std::vector<float> scores(1000);
    for (size_t index = 0; index < scores.size(); ++index)
    {
        scores[index] = static_cast<float>(std::sin(static_cast<double>(index) * 0.37));
    }

    const auto collect = [&](const size_t block)
    {
        irt::features::priv::DinoTopK top(20);
        for (size_t begin = 0; begin < scores.size(); begin += block)
        {
            const size_t count = std::min(block, scores.size() - begin);
            for (size_t index = 0; index < count; ++index)
            {
                top.push(scores[begin + index], begin + index);
            }
        }
        return top.sorted();
    };

    const auto reference = collect(scores.size());
    const std::vector<size_t> blocks{1U, 7U, 64U, 333U};
    for (const auto block : blocks)
    {
        const auto other = collect(block);
        ASSERT_EQ(reference.size(), other.size());
        for (size_t index = 0; index < reference.size(); ++index)
        {
            EXPECT_EQ(reference[index].second, other[index].second);
            EXPECT_NEAR(reference[index].first, other[index].first, 1e-6F);
        }
    }
}

TEST(DinoRegionSearchFusion, QuotasBackfillAndDuplicateMergingAreCounted)
{
    auto make = [](const int view_id, const double x0, const double y0, const double size, const float score)
    {
        DinoCandidate candidate;
        candidate.image_id  = 1;
        candidate.view_id   = view_id;
        candidate.from_region = true;
        candidate.region_score = score;
        candidate.score        = score;
        candidate.source_bbox  = DinoRect{x0, y0, x0 + size, y0 + size};
        return candidate;
    };

    std::vector<DinoCandidate> region;
    for (int index = 0; index < 30; ++index)
    {
        region.push_back(make(index, index * 100.0, 0.0, 50.0, 1.0F - 0.01F * static_cast<float>(index)));
    }
    std::vector<DinoCandidate> local;
    for (int index = 0; index < 30; ++index)
    {
        local.push_back(make(100 + index, index * 100.0, 0.0, 50.0, 0.9F - 0.01F * static_cast<float>(index)));
    }

    irt::features::DinoRegionSearchConfig config;
    config.coarse_scan.coarse_k = 10;

    const auto fused = irt::features::priv::dinoFuseCandidates(region, local, config);
    EXPECT_LE(fused.candidates.size(), config.coarse_scan.coarse_k);
    EXPECT_GT(fused.region_taken, 0U);
    EXPECT_GT(fused.local_taken, 0U);
    EXPECT_EQ(fused.candidates.size(), fused.region_taken + fused.local_taken);

    // 同一图片的重叠候选必须合并，而不是按 image_id 整张删除。
    std::vector<DinoCandidate> duplicated{make(0, 0.0, 0.0, 100.0, 0.8F), make(1, 1.0, 1.0, 100.0, 0.7F)};
    const auto merged = irt::features::priv::dinoFuseCandidates(duplicated, {}, config);
    EXPECT_EQ(merged.candidates.size(), 1U);
    EXPECT_EQ(merged.duplicates_merged, 1U);
    EXPECT_NEAR(merged.candidates.front().source_bbox.x0, 0.0, 1e-9);

    // 分开的位置不能被合并。
    std::vector<DinoCandidate> separate{make(0, 0.0, 0.0, 100.0, 0.8F), make(1, 500.0, 500.0, 100.0, 0.7F)};
    const auto kept = irt::features::priv::dinoFuseCandidates(separate, {}, config);
    EXPECT_EQ(kept.candidates.size(), 2U);
}

TEST(DinoRegionSearchFusion, NmsSuppressesOnlyWithinTheSameImage)
{
    auto make = [](const int64_t image_id, const double x0, const float score)
    {
        irt::features::priv::DinoMatchResult result;
        result.image_id = image_id;
        result.bbox     = DinoRect{x0, 0.0, x0 + 100.0, 100.0};
        result.score    = score;
        return result;
    };

    std::vector<irt::features::priv::DinoMatchResult> results{make(1, 0.0, 0.9F), make(1, 5.0, 0.8F),
                                                              make(2, 5.0, 0.7F), make(1, 500.0, 0.6F)};
    irt::features::priv::dinoNmsWithinImages(results, 0.5);
    ASSERT_EQ(results.size(), 3U);
    EXPECT_FLOAT_EQ(results.front().score, 0.9F);
    EXPECT_EQ(std::count_if(results.begin(), results.end(),
                            [](const irt::features::priv::DinoMatchResult &result)
                            { return result.image_id == 2; }),

              1);
}
TEST(DinoResourceTest, FeatureCacheUsesByteBudgetAndContentScopedKey)
{
    DinoFeatureGrid grid;
    grid.channels = 1;
    grid.tokens   = {1.0F};
    grid.valid_area = {1.0F};

    DinoFeatureGridCache cache(2U * sizeof(float));
    const auto key_a = irt::features::priv::dinoFeatureCacheKey("image-a", "extractor-a", DinoRect{0.0, 0.0, 1.0, 1.0});
    const auto key_b = irt::features::priv::dinoFeatureCacheKey("image-b", "extractor-a", DinoRect{0.0, 0.0, 1.0, 1.0});
    const auto key_c = irt::features::priv::dinoFeatureCacheKey("image-a", "extractor-b", DinoRect{0.0, 0.0, 1.0, 1.0});
    ASSERT_NE(key_a, key_b);
    ASSERT_NE(key_a, key_c);

    cache.insert(key_a, std::make_shared<DinoFeatureGrid>(grid));
    cache.insert(key_b, std::make_shared<DinoFeatureGrid>(grid));

    EXPECT_EQ(cache.bytes(), 2U * sizeof(float));
    EXPECT_EQ(cache.find(key_a), nullptr);
    EXPECT_NE(cache.find(key_b), nullptr);
    EXPECT_EQ(cache.hits(), 1U);
    EXPECT_EQ(cache.misses(), 1U);
}

TEST(DinoResourceTest, ImageCacheAccountsForDecodedRowStride)
{
    auto make_image = []
    {
        auto image = std::make_shared<DinoCanonicalImage>();
        image->image = cv::Mat(2, 2, CV_8UC3, cv::Scalar(7, 8, 9)).clone();
        return image;
    };

    DinoImageCache cache(12U);
    cache.insert("image-a", make_image());
    cache.insert("image-b", make_image());

    EXPECT_EQ(cache.bytes(), 12U);
    EXPECT_EQ(cache.find("image-a"), nullptr);
    EXPECT_NE(cache.find("image-b"), nullptr);
}

TEST(DinoRegionSearchScan, SpatialTopTwoMatchesAcrossAvailableBackends)
{
    using namespace irt::features::priv;
    // Three views exercise ordinary, singleton, and block-tail ranges.
    constexpr int dim = 96, query_count = 3;
    std::vector<int8_t> codes(10U * dim, 0);
    std::vector<float> factors(10U, 1.f);
    for (size_t p = 0; p < 10; ++p) codes[p * dim + p % query_count] = 1;
    std::vector<float> query(query_count * dim, 0.f);
    for (int q = 0; q < query_count; ++q) query[q * dim + q] = 1;
    const size_t offsets[]{0, 5, 6}, counts[]{5, 1, 4};
    DinoCompactBlock block{codes.data(), factors.data(), 10, dim};
    std::vector<retrieval::Pair> reference(3 * query_count), actual(reference.size());
    DinoSimilarityReducer cpu(DinoSimilarityBackend::Cpu, dim);
    cpu.matchViewGroup(block, offsets, counts, 3, query.data(), query_count, reference.data());
    EXPECT_EQ(reference[0].first.index, 0);
    EXPECT_EQ(reference[0].second.index, 3);
    EXPECT_EQ(reference[3].second.index, -1);
    if (!dinoCudaSimilarityAvailable()) GTEST_SKIP() << "CUDA unavailable; CPU pair checks passed";
    DinoSimilarityReducer gpu(DinoSimilarityBackend::Cuda, dim);
    gpu.matchViewGroup(block, offsets, counts, 3, query.data(), query_count, actual.data());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(reference[i].first.index, actual[i].first.index);
        EXPECT_EQ(reference[i].second.index, actual[i].second.index);
        EXPECT_NEAR(reference[i].first.score, actual[i].first.score, 1e-5f);
        if (reference[i].second.index >= 0) EXPECT_NEAR(reference[i].second.score, actual[i].second.score, 1e-5f);
    }
}

TEST(DinoRegionSearchContract, RequestsPreserveBatchOrder)
{
    const auto requests = irt::features::dinoSearchRequestsFromJson(
        R"([{"request_id": "square", "query_path": "a.png", "bbox": [0, 0, 40, 40]}, {"request_id": "small", "query_path": "b.png", "bbox": [5, 5, 15, 15]}])");
    ASSERT_EQ(requests.size(), 2U);
    EXPECT_EQ(requests[1].request_id, "small");
}

TEST(DinoRegionSearchBuild, BuildRejectsEmptyAndDuplicateItems)
{
    irt::features::DinoRegionSearchConfig config;
    config.model.weights_file = "nonexistent.wts";
    config.runtime.model_runtime = irt::model::ModelRuntime("cpu");

    const auto index_dir = std::filesystem::path(testing::TempDir()) / "inferrt_dino_build_val";

    // Reject empty list
    EXPECT_THROW(
        (void)irt::features::DinoRegionSearch::build(std::vector<irt::features::DinoImageItem>{}, config, index_dir),
        irt::Exception);

    // Reject duplicate image_ids
    std::vector<irt::features::DinoImageItem> dup_items = {
        {100, "a.jpg"},
        {100, "b.jpg"},
    };
    EXPECT_THROW(
        (void)irt::features::DinoRegionSearch::build(dup_items, config, index_dir),
        irt::Exception);
}


TEST(DinoRegionSearchContract, HierarchicalJsonRoundTripPreservesAllFields)
{
    irt::features::DinoRegionSearchConfig original;
    original.preset_id = "custom_preset_v1";
    original.model.model_name = "dinov2_vits14_reg4";
    original.model.weights_id = "custom_weights_01";
    original.model.weights_file = "models/custom.wts";
    original.model.encoder_edge = 518;

    original.gallery_views.gallery_tile_edges = {518, 1036};
    original.gallery_views.view_overlap = 0.20;

    original.descriptors.region_window_ratios = {0.125, 0.25, 0.5, 1.0};
    original.descriptors.region_window_stride_ratio = 0.10;
    original.descriptors.region_min_valid_fraction = 0.08;
    original.descriptors.coarse_dimension = 128;
    original.descriptors.local_representatives = 128;
    original.descriptors.merge_enabled = true;
    original.descriptors.merge_epsilon = 0.12;
    original.descriptors.max_leaf_side_patches = 6;
    original.descriptors.quantize_int8 = true;

    original.query_features.query_roi_target_lengths = {128.0, 256.0, 512.0};
    original.query_features.query_local_cells = 4;
    original.query_features.query_local_max_per_cell = 2;
    original.query_features.query_min_local_evidence = 2;

    original.coarse_scan.region_topk = 150;
    original.coarse_scan.channel_candidate_limit = 400;
    original.coarse_scan.coarse_k = 120;
    original.coarse_scan.coarse_dedup_iou = 0.65;
    original.coarse_scan.coarse_dedup_area_ratio = 1.8;
    original.coarse_scan.final_k = 40;

    original.fine_match.fine_verify_k = 25;
    original.fine_match.fine_candidate_expand = 1.2;
    original.fine_match.fine_template_scale_step = 1.414;
    original.fine_match.fine_template_max_sizes = 8;
    original.fine_match.fine_peaks_per_candidate = 3;
    original.fine_match.fine_refinement_rounds = 2;
    original.fine_match.fine_match_cosine_threshold = 0.45;
    original.fine_match.fine_nms_iou = 0.55;
    original.fine_match.consistency_mode = irt::features::DinoConsistencyMode::Instance;
    original.fine_match.score_weight_template = 0.5;
    original.fine_match.score_weight_coverage = 0.3;
    original.fine_match.score_weight_consistency = 0.2;

    original.decision.enable_decision_threshold = true;
    original.decision.decision_threshold = 0.88;

    original.runtime.model_runtime = irt::model::ModelRuntime::parse("cuda:0");
    original.runtime.model_precision = irt::model::ModelPrecision::FP16;
    original.runtime.model_batch_size = 4;
    original.runtime.query_deadline_ms = 45000;
    original.runtime.region_scan_block = 2048;
    original.runtime.scan_backend = irt::features::DinoScanBackend::Cuda;

    original.diagnostics.validated_min_image_edge = 64;
    original.diagnostics.validated_max_image_edge = 4096;
    original.diagnostics.validated_min_target_short_px = 16.0;
    original.diagnostics.validated_max_target_aspect = 8.0;

    // Serialize to JSON
    const std::string json = irt::features::dinoConfigToJson(original);

    // Parse back from JSON
    const auto parsed = irt::features::dinoConfigFromJson(json);

    EXPECT_EQ(parsed.preset_id, original.preset_id);
    EXPECT_EQ(parsed.model.model_name, original.model.model_name);
    EXPECT_EQ(parsed.model.weights_id, original.model.weights_id);
    EXPECT_EQ(parsed.model.weights_file, original.model.weights_file);
    EXPECT_EQ(parsed.model.encoder_edge, original.model.encoder_edge);

    EXPECT_EQ(parsed.gallery_views.gallery_tile_edges, original.gallery_views.gallery_tile_edges);
    EXPECT_DOUBLE_EQ(parsed.gallery_views.view_overlap, original.gallery_views.view_overlap);

    EXPECT_EQ(parsed.descriptors.region_window_ratios, original.descriptors.region_window_ratios);
    EXPECT_DOUBLE_EQ(parsed.descriptors.region_window_stride_ratio, original.descriptors.region_window_stride_ratio);
    EXPECT_DOUBLE_EQ(parsed.descriptors.region_min_valid_fraction, original.descriptors.region_min_valid_fraction);
    EXPECT_EQ(parsed.descriptors.coarse_dimension, original.descriptors.coarse_dimension);
    EXPECT_EQ(parsed.descriptors.local_representatives, original.descriptors.local_representatives);
    EXPECT_EQ(parsed.descriptors.merge_enabled, original.descriptors.merge_enabled);
    EXPECT_DOUBLE_EQ(parsed.descriptors.merge_epsilon, original.descriptors.merge_epsilon);
    EXPECT_EQ(parsed.descriptors.max_leaf_side_patches, original.descriptors.max_leaf_side_patches);
    EXPECT_EQ(parsed.descriptors.quantize_int8, original.descriptors.quantize_int8);

    EXPECT_EQ(parsed.query_features.query_roi_target_lengths, original.query_features.query_roi_target_lengths);
    EXPECT_EQ(parsed.query_features.query_local_cells, original.query_features.query_local_cells);
    EXPECT_EQ(parsed.query_features.query_local_max_per_cell, original.query_features.query_local_max_per_cell);
    EXPECT_EQ(parsed.query_features.query_min_local_evidence, original.query_features.query_min_local_evidence);

    EXPECT_EQ(parsed.coarse_scan.region_topk, original.coarse_scan.region_topk);
    EXPECT_EQ(parsed.coarse_scan.channel_candidate_limit, original.coarse_scan.channel_candidate_limit);
    EXPECT_EQ(parsed.coarse_scan.coarse_k, original.coarse_scan.coarse_k);
    EXPECT_DOUBLE_EQ(parsed.coarse_scan.coarse_dedup_iou, original.coarse_scan.coarse_dedup_iou);
    EXPECT_DOUBLE_EQ(parsed.coarse_scan.coarse_dedup_area_ratio, original.coarse_scan.coarse_dedup_area_ratio);
    EXPECT_EQ(parsed.coarse_scan.final_k, original.coarse_scan.final_k);

    EXPECT_EQ(parsed.fine_match.fine_verify_k, original.fine_match.fine_verify_k);
    EXPECT_DOUBLE_EQ(parsed.fine_match.fine_candidate_expand, original.fine_match.fine_candidate_expand);
    EXPECT_DOUBLE_EQ(parsed.fine_match.fine_template_scale_step, original.fine_match.fine_template_scale_step);
    EXPECT_EQ(parsed.fine_match.fine_template_max_sizes, original.fine_match.fine_template_max_sizes);
    EXPECT_EQ(parsed.fine_match.fine_peaks_per_candidate, original.fine_match.fine_peaks_per_candidate);
    EXPECT_EQ(parsed.fine_match.fine_refinement_rounds, original.fine_match.fine_refinement_rounds);
    EXPECT_DOUBLE_EQ(parsed.fine_match.fine_match_cosine_threshold, original.fine_match.fine_match_cosine_threshold);
    EXPECT_DOUBLE_EQ(parsed.fine_match.fine_nms_iou, original.fine_match.fine_nms_iou);
    EXPECT_EQ(parsed.fine_match.consistency_mode, original.fine_match.consistency_mode);
    EXPECT_DOUBLE_EQ(parsed.fine_match.score_weight_template, original.fine_match.score_weight_template);
    EXPECT_DOUBLE_EQ(parsed.fine_match.score_weight_coverage, original.fine_match.score_weight_coverage);
    EXPECT_DOUBLE_EQ(parsed.fine_match.score_weight_consistency, original.fine_match.score_weight_consistency);

    EXPECT_EQ(parsed.decision.enable_decision_threshold, original.decision.enable_decision_threshold);
    EXPECT_DOUBLE_EQ(parsed.decision.decision_threshold, original.decision.decision_threshold);

    EXPECT_EQ(parsed.runtime.model_runtime, original.runtime.model_runtime);
    EXPECT_EQ(parsed.runtime.model_precision, original.runtime.model_precision);
    EXPECT_EQ(parsed.runtime.model_batch_size, original.runtime.model_batch_size);
    EXPECT_EQ(parsed.runtime.query_deadline_ms, original.runtime.query_deadline_ms);
    EXPECT_EQ(parsed.runtime.region_scan_block, original.runtime.region_scan_block);
    EXPECT_EQ(parsed.runtime.scan_backend, original.runtime.scan_backend);

    EXPECT_EQ(parsed.diagnostics.validated_min_image_edge, original.diagnostics.validated_min_image_edge);
    EXPECT_EQ(parsed.diagnostics.validated_max_image_edge, original.diagnostics.validated_max_image_edge);
    EXPECT_DOUBLE_EQ(parsed.diagnostics.validated_min_target_short_px, original.diagnostics.validated_min_target_short_px);
    EXPECT_DOUBLE_EQ(parsed.diagnostics.validated_max_target_aspect, original.diagnostics.validated_max_target_aspect);
}

TEST(DinoRegionSearchContract, IndexSummaryReadsOnlyJsonMetadata)
{
    namespace fs = std::filesystem;
    using irt::features::DinoRegionSearch;
    const auto root = fs::path(testing::TempDir()) / "inferrt_summary_only";
    const auto metadata = root / "index.json";
    fs::create_directories(root);
    fs::remove(metadata);
    EXPECT_FALSE(DinoRegionSearch::readIndexSummary(root).exists);
    std::ofstream(metadata) << R"({"manifest":{"model_name":"dinov2_vits14_reg4","weights_id":"reg4","encoder_edge":518,"view_overlap":0.5,"quantize_int8":true},"images":[{"image_id":42},{"image_id":99}]})";
    const auto summary = DinoRegionSearch::readIndexSummary(root);
    EXPECT_TRUE(summary.exists);
    EXPECT_TRUE(summary.valid);
    EXPECT_EQ(summary.total_images, 2U);
    EXPECT_EQ(summary.model_name, "dinov2_vits14_reg4");
    EXPECT_EQ(summary.weights_id, "reg4");
    EXPECT_EQ(summary.encoder_edge, 518);
    EXPECT_DOUBLE_EQ(summary.view_overlap, 0.5);
    EXPECT_TRUE(summary.quantize_int8);
    std::ofstream(metadata) << "{";
    const auto incomplete = DinoRegionSearch::readIndexSummary(root);
    EXPECT_TRUE(incomplete.exists);
    EXPECT_FALSE(incomplete.valid);
    fs::remove(metadata);
    fs::remove(root);
}

TEST(DinoRegionSearchContract, NeedsRebuildAndValidateContractOnHardParameters)
{
    const auto root = std::filesystem::path(testing::TempDir()) / "inferrt_dino_contract_test";
    std::filesystem::remove_all(root);

    irt::features::DinoRegionSearchConfig base_config;
    base_config.model.model_name = "dinov2_vits14_reg4";
    base_config.model.weights_id = "dinov2_vits14_reg4_default";
    base_config.model.weights_file = root / "dinov2.wts";
    base_config.model.encoder_edge = 518;
    base_config.descriptors.coarse_dimension = 64;
    base_config.descriptors.quantize_int8 = false;

    // 1. Non-existent directory requires rebuild
    EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, base_config));

    // 2. Create valid index with contract
    ASSERT_TRUE(std::filesystem::create_directory(root));
    std::ofstream(base_config.model.weights_file) << "weights-a";
    {
        auto contract = irt::features::priv::DinoIndexContract::fromConfig(base_config);
        contract.coarse_dimension = 64;
        contract.quantize_int8 = false;
        irt::features::priv::DinoIndexWriter writer(root, contract);
        irt::features::priv::DinoImageIdentity img;
        img.image_id = 101;
        img.width = img.height = 64;
        writer.addImage(img);
        const auto view_id = writer.addView(0, makePlan(64, 64));
        irt::features::priv::DinoRegionDescriptor region{};
        region.grid_row = 0;
        region.grid_height = region.grid_width = 1;
        region.valid_fraction = 1.0f;
        std::vector<float> vec(64, 0.0f);
        writer.addRegion(view_id, region, vec);
        irt::features::priv::DinoLocalLeaf local{};
        local.grid_row = local.rep_row = 0;
        local.grid_height = local.grid_width = local.member_count = 1;
        writer.addLocal(view_id, local, vec);
        writer.finish();
    }

    // 3. Matching config -> needsRebuild is false, reader validateContract passes
    EXPECT_FALSE(irt::features::DinoRegionSearch::needsRebuild(root, base_config));
    {
        irt::features::priv::DinoIndexReader reader(root);
        EXPECT_NO_THROW(reader.validateContract(base_config));
    }

    // 4. Changing Dynamic (D) parameters -> needsRebuild is FALSE, validateContract passes
    {
        auto d_config = base_config;
        d_config.model.weights_file = root / "relocated.wts";
        std::filesystem::copy_file(base_config.model.weights_file, d_config.model.weights_file);
        d_config.runtime.model_batch_size = 8;
        d_config.runtime.scan_backend = irt::features::DinoScanBackend::Cpu;
        d_config.coarse_scan.coarse_k = 200;
        d_config.fine_match.fine_verify_k = 64;
        d_config.decision.decision_threshold = 0.95;

        EXPECT_FALSE(irt::features::DinoRegionSearch::needsRebuild(root, d_config));
        irt::features::priv::DinoIndexReader reader(root);
        EXPECT_NO_THROW(reader.validateContract(d_config));
        const auto stamp = std::filesystem::last_write_time(d_config.model.weights_file);
        std::ofstream(d_config.model.weights_file) << "weights-b";
        std::filesystem::last_write_time(d_config.model.weights_file, stamp);
        EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, d_config));
        EXPECT_THROW(reader.validateContract(d_config), irt::Exception);
    }

    // 5. Changing Hard (H) parameters -> needsRebuild is TRUE, validateContract throws NOT_READY
    // 5a. weights_id changed
    {
        auto h_config = base_config;
        h_config.model.weights_id = "dinov2_new_version";
        EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, h_config));
        irt::features::priv::DinoIndexReader reader(root);
        try
        {
            reader.validateContract(h_config);
            FAIL() << "Expected validateContract to throw NOT_READY";
        }
        catch (const irt::Exception &e)
        {
            EXPECT_EQ(e.code(), irt::Status::NOT_READY);
        }
    }

    // 5b. model_name changed
    {
        auto h_config = base_config;
        h_config.model.model_name = "dinov3_vits16";
        h_config.model.encoder_edge = 512;
        EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, h_config));
        irt::features::priv::DinoIndexReader reader(root);
        try
        {
            reader.validateContract(h_config);
            FAIL() << "Expected validateContract to throw NOT_READY";
        }
        catch (const irt::Exception &e)
        {
            EXPECT_EQ(e.code(), irt::Status::NOT_READY);
        }
    }

    // 5c. encoder_edge changed
    {
        auto h_config = base_config;
        h_config.model.encoder_edge = 700;
        EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, h_config));
        irt::features::priv::DinoIndexReader reader(root);
        EXPECT_THROW(reader.validateContract(h_config), irt::Exception);
    }

    // 5d. quantize_int8 changed
    {
        auto h_config = base_config;
        h_config.descriptors.quantize_int8 = true;
        EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, h_config));
        irt::features::priv::DinoIndexReader reader(root);
        EXPECT_THROW(reader.validateContract(h_config), irt::Exception);
    }

    // 5e. view_overlap changed
    {
        auto h_config = base_config;
        h_config.gallery_views.view_overlap = 0.50;
        EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, h_config));
        irt::features::priv::DinoIndexReader reader(root);
        EXPECT_THROW(reader.validateContract(h_config), irt::Exception);
    }

    // 6. encoder_edge = 0 is rejected; explicit positive value required
    {
        auto invalid_config = base_config;
        invalid_config.model.encoder_edge = 0;
        EXPECT_THROW(invalid_config.validate(), irt::Exception);
        EXPECT_THROW((void)irt::features::DinoRegionSearch::needsRebuild(root, invalid_config), irt::Exception);
    }

    // The published summary is derived from metadata even without the model or descriptor payloads.
    ASSERT_TRUE(std::filesystem::remove(base_config.model.weights_file));
    EXPECT_TRUE(irt::features::DinoRegionSearch::needsRebuild(root, base_config));
    const auto published = irt::features::priv::DinoIndexReader(root).indexPath();
    ASSERT_TRUE(std::filesystem::remove(published / "local_vectors.f32"));
    const auto summary = irt::features::DinoRegionSearch::readIndexSummary(root);
    ASSERT_TRUE(summary.valid);
    EXPECT_EQ(summary.total_images, 1U);
    EXPECT_EQ(summary.weights_id, base_config.model.weights_id);
    EXPECT_FALSE(summary.quantize_int8);
    EXPECT_THROW((void)irt::features::priv::DinoIndexReader(root), irt::Exception);

    std::filesystem::remove_all(root);
}

TEST(DinoRegionSearchFineMatch, RigidSupplementUsesRemainingBudgetWhenSparseIsEmptyOrSmall)
{
    EXPECT_EQ(irt::features::priv::dinoSelectVerificationSlots(0U, 2U, 10U, 1U), 1U);
    EXPECT_EQ(irt::features::priv::dinoSelectVerificationSlots(1U, 5U, 10U, 6U), 5U);
    EXPECT_EQ(irt::features::priv::dinoSelectVerificationSlots(6U, 4U, 10U, 6U), 3U);
    EXPECT_EQ(irt::features::priv::dinoSelectVerificationSlots(1U, 2U, 10U, 1U), 0U);
}

TEST(DinoRegionSearchScan, CudaProbeRejectsInvalidDeviceWithoutTouchingActiveDevice)
{
    EXPECT_FALSE(irt::features::priv::dinoCudaSimilarityAvailable(999999));
}

TEST(DinoRegionSearchBuild, ViewFailureRollsBackPartialImageAndContinues)
{
    namespace fs = std::filesystem;
    const auto root = fs::path(testing::TempDir()) / "inferrt_dino_p0_6_rollback";
    fs::remove_all(root);
    fs::create_directories(root);

    const auto img1 = root / "img1.png";
    const auto img2 = root / "img2.png";
    const auto img3 = root / "img3.png";
    cv::Mat    bgr(64, 64, CV_8UC3, cv::Scalar(10, 20, 30));
    ASSERT_TRUE(cv::imwrite(img1.string(), bgr));
    ASSERT_TRUE(cv::imwrite(img2.string(), bgr));
    ASSERT_TRUE(cv::imwrite(img3.string(), bgr));

    irt::features::DinoRegionSearchConfig config;
    config.model.weights_file                = "dummy.wts";
    config.model.encoder_edge                = 32;
    config.gallery_views.gallery_tile_edges  = {32};
    config.descriptors.coarse_dimension      = 64;
    config.descriptors.local_representatives = 64;
    config.descriptors.quantize_int8         = false;
    config.runtime.model_runtime             = irt::model::ModelRuntime("cpu");

    const std::vector<irt::features::DinoImageItem> items{
        {101, img1},
        {202, img2},
        {303, img3},
    };

    const auto extractor = [&](const irt::features::priv::DinoCanonicalImage &canonical,
                               const std::vector<irt::features::priv::DinoViewPlan> &plans)
    {
        if (canonical.record.image_id == 202)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "simulated view extraction failure");
        }
        std::vector<irt::features::priv::DinoFeatureGrid> grids;
        grids.reserve(plans.size());
        for (const auto &plan : plans)
        {
            irt::features::priv::DinoFeatureGrid grid;
            grid.plan       = plan;
            grid.channels   = 64;
            const size_t pc = static_cast<size_t>(plan.grid_height) * static_cast<size_t>(plan.grid_width);
            grid.tokens.assign(pc * 64U, 0.5F);
            grid.valid_area.assign(pc, 1.0F);
            grids.push_back(std::move(grid));
        }
        return grids;
    };

    const auto report = irt::features::priv::dinoBuildItemsWithViewExtractor(
        items, config, root / "index", "weights-sha", 16, 32, 1U, extractor);
    EXPECT_EQ(report.image_count, 2U);
    EXPECT_EQ(report.failed_image_count, 1U);
    ASSERT_EQ(report.failed_files.size(), 1U);
    ASSERT_EQ(report.images.size(), 2U);
    EXPECT_EQ(report.images[0].image_id, 101);
    EXPECT_EQ(report.images[1].image_id, 303);

    {
        irt::features::priv::DinoIndexReader reader(root / "index");
        EXPECT_EQ(reader.images().size(), 2U);
        EXPECT_EQ(reader.images()[0].image_id, 101);
        EXPECT_EQ(reader.images()[1].image_id, 303);
    }

    fs::remove_all(root);
}

TEST(DinoRegionSearchBuild, StrictBuildFailurePreservesPreviousPublishedGeneration)
{
    namespace fs = std::filesystem;
    const auto root = fs::path(testing::TempDir()) / "inferrt_dino_strict_build_preserves_gen";
    fs::remove_all(root);
    fs::create_directories(root);

    const auto img1    = root / "img1.png";
    const auto img2    = root / "img2.png";
    const auto corrupt = root / "corrupt.jpg";
    cv::Mat    bgr(64, 64, CV_8UC3, cv::Scalar(15, 35, 55));
    ASSERT_TRUE(cv::imwrite(img1.string(), bgr));
    ASSERT_TRUE(cv::imwrite(img2.string(), bgr));
    {
        std::ofstream bad(corrupt, std::ios::binary);
        ASSERT_TRUE(bad.is_open());
        bad << "not-a-valid-jpeg-image";
    }

    irt::features::DinoRegionSearchConfig config;
    config.model.weights_file                = "dummy.wts";
    config.model.encoder_edge                = 32;
    config.gallery_views.gallery_tile_edges  = {32};
    config.descriptors.coarse_dimension      = 64;
    config.descriptors.local_representatives = 64;
    config.descriptors.quantize_int8         = false;
    config.runtime.model_runtime             = irt::model::ModelRuntime("cpu");

    const auto extractor = [&](const irt::features::priv::DinoCanonicalImage &,
                               const std::vector<irt::features::priv::DinoViewPlan> &plans)
    {
        std::vector<irt::features::priv::DinoFeatureGrid> grids;
        grids.reserve(plans.size());
        for (const auto &plan : plans)
        {
            irt::features::priv::DinoFeatureGrid grid;
            grid.plan       = plan;
            grid.channels   = 64;
            const size_t pc = static_cast<size_t>(plan.grid_height) * static_cast<size_t>(plan.grid_width);
            grid.tokens.assign(pc * 64U, 0.5F);
            grid.valid_area.assign(pc, 1.0F);
            grids.push_back(std::move(grid));
        }
        return grids;
    };

    const auto index_dir = root / "index";
    const auto read_current = [&]()
    {
        std::ifstream file(index_dir / "CURRENT", std::ios::binary);
        EXPECT_TRUE(file.is_open());
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };

    // 1. Build generation G1 with 2 valid images.
    const std::vector<irt::features::DinoImageItem> g1_items{{101, img1}, {202, img2}};
    const auto g1_report = irt::features::priv::dinoBuildItemsWithViewExtractor(
        g1_items, config, index_dir, "weights-sha", 16, 32, 1U, extractor);
    EXPECT_FALSE(g1_report.ready_with_errors);
    EXPECT_EQ(g1_report.image_count, 2U);
    const std::string g1_current = read_current();
    ASSERT_FALSE(g1_current.empty());
    {
        irt::features::priv::DinoIndexReader reader(index_dir);
        ASSERT_EQ(reader.images().size(), 2U);
        EXPECT_EQ(reader.images()[0].image_id, 101);
        EXPECT_EQ(reader.images()[1].image_id, 202);
    }

    // 2. Strict build with mixed [valid, corrupt] must throw and preserve G1 completely.
    const std::vector<irt::features::DinoImageItem> mixed_items{{101, img1}, {303, corrupt}};
    irt::features::DinoOperationControl             strict_control;
    strict_control.allow_partial_failures = false;
    EXPECT_THROW((void)irt::features::priv::dinoBuildItemsWithViewExtractor(
                     mixed_items, config, index_dir, "weights-sha", 16, 32, 1U, extractor, {}, strict_control),
                 irt::Exception);

    EXPECT_EQ(read_current(), g1_current);
    {
        irt::features::priv::DinoIndexReader reader(index_dir);
        ASSERT_EQ(reader.images().size(), 2U);
        EXPECT_EQ(reader.images()[0].image_id, 101);
        EXPECT_EQ(reader.images()[1].image_id, 202);
    }

    // 3. Default allow_partial_failures=true still publishes 1 image with ready_with_errors=true.
    irt::features::DinoOperationControl partial_control;
    EXPECT_TRUE(partial_control.allow_partial_failures);
    const auto partial_report = irt::features::priv::dinoBuildItemsWithViewExtractor(
        mixed_items, config, index_dir, "weights-sha", 16, 32, 1U, extractor, {}, partial_control);
    EXPECT_TRUE(partial_report.ready_with_errors);
    EXPECT_EQ(partial_report.image_count, 1U);
    EXPECT_EQ(partial_report.failed_image_count, 1U);
    EXPECT_NE(read_current(), g1_current);
    {
        irt::features::priv::DinoIndexReader reader(index_dir);
        ASSERT_EQ(reader.images().size(), 1U);
        EXPECT_EQ(reader.images()[0].image_id, 101);
    }

    fs::remove_all(root);
}

TEST(DinoRegionSearchBuild, StrictBuildWithRealWeightsPreservesPreviousPublishedGeneration)
{
    namespace fs = std::filesystem;
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
    {
        weights = std::getenv("INFERRT_DINO_SESSION_WEIGHTS");
    }
    if (!weights)
    {
        GTEST_SKIP() << "Set ROI_DINO_WEIGHTS or INFERRT_DINO_SESSION_WEIGHTS for real-weights strict build test";
    }

    const auto root = fs::path(testing::TempDir()) / "inferrt_dino_strict_real_weights";
    fs::remove_all(root);
    fs::create_directories(root);

    const auto img1    = root / "img1.png";
    const auto img2    = root / "img2.png";
    const auto missing = root / "missing.png";
    cv::Mat    bgr(128, 128, CV_8UC3);
    cv::RNG(7).fill(bgr, cv::RNG::UNIFORM, 0, 255);
    ASSERT_TRUE(cv::imwrite(img1.string(), bgr));
    ASSERT_TRUE(cv::imwrite(img2.string(), bgr));

    auto cfg = sessionConfig(weights);
    const auto index_dir = root / "index";
    const auto read_current = [&]()
    {
        std::ifstream file(index_dir / "CURRENT", std::ios::binary);
        EXPECT_TRUE(file.is_open());
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };

    const auto g1_report = irt::features::DinoRegionSearch::build(
        std::vector<irt::features::DinoImageItem>{{11, img1}, {22, img2}}, cfg, index_dir);
    ASSERT_FALSE(g1_report.ready_with_errors);
    ASSERT_EQ(g1_report.image_count, 2U);
    const std::string g1_current = read_current();

    irt::features::DinoOperationControl strict_control;
    strict_control.allow_partial_failures = false;
    EXPECT_THROW((void)irt::features::DinoRegionSearch::build(
                     std::vector<irt::features::DinoImageItem>{{11, img1}, {33, missing}}, cfg, index_dir, {},
                     strict_control),
                 irt::Exception);

    EXPECT_EQ(read_current(), g1_current);
    {
        irt::features::priv::DinoIndexReader reader(index_dir);
        ASSERT_EQ(reader.images().size(), 2U);
        EXPECT_EQ(reader.images()[0].image_id, 11);
        EXPECT_EQ(reader.images()[1].image_id, 22);
    }

    fs::remove_all(root);
}
