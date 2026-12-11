/**
 * @file TestRoiSearch.cpp
 * @brief ``RoiSearch`` API 与输入校验单元测试。
 */

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdlib>
#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Status.h>
#include <inferrt/search/RoiSearch.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

/**
 * @brief 自动清理的临时目录。
 */
class TempDir
{
public:
    TempDir()
    {
        static std::atomic<int> counter{0};
        path_ = fs::temp_directory_path()
              / fs::path("inferrt_roi_search_test_" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
        fs::create_directories(path_);
    }

    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    const fs::path &path() const noexcept
    {
        return path_;
    }

    TempDir(const TempDir &)            = delete;
    TempDir &operator=(const TempDir &) = delete;

private:
    fs::path path_; ///< 临时目录路径。
};

/**
 * @brief 写入一个占位文件。
 */
void writeFile(const fs::path &path)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path) << "x";
}

template<typename Fn>
void expectIrtExceptionCode(Fn &&fn, irt::Status expected_code)
{
    try
    {
        std::forward<Fn>(fn)();
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), expected_code);
    }
}

} // namespace

TEST(RoiSearchTest, DefaultConstructsNotReadySearcher)
{
    const irt::search::RoiSearch search;

    EXPECT_EQ(search.config().model_name, irt::search::RoiSearch::kDefaultModelName);
    EXPECT_EQ(search.config().feature_name, irt::search::RoiSearch::kDefaultFeatureName);
    EXPECT_EQ(search.config().model_runtime, irt::model::ModelRuntime{});
    EXPECT_EQ(search.config().model_precision, irt::model::ModelPrecision::FP16);
    EXPECT_EQ(search.config().faiss_backend, irt::search::FaissBackend::GPU);
    EXPECT_EQ(search.config().patch_size, 16);
    EXPECT_FLOAT_EQ(search.config().crop_margin, 0.05f);
    EXPECT_FLOAT_EQ(search.config().background_keep, 1.0f);
    EXPECT_FLOAT_EQ(search.config().spatial_weight, 0.0f);
    EXPECT_EQ(search.config().max_detail_views, 0);
    EXPECT_FALSE(search.isReady());
    EXPECT_TRUE(search.indexPath().empty());
    EXPECT_TRUE(search.galleryIds().empty());
    EXPECT_EQ(search.featureDim(), 0);
}

TEST(RoiSearchTest, ConstructorStoresConfig)
{
    irt::search::RoiSearchConfig config;
    config.exact_search     = false;
    config.model_name       = "dinov2_vits14";
    config.feature_name     = "x_norm_patchtokens";
    config.model_runtime    = irt::model::ModelRuntime::parse("onnxruntime:2");
    config.model_precision  = irt::model::ModelPrecision::FP16;
    config.norm             = irt::features::FeatureNorm::L2;
    config.faiss_backend    = irt::search::FaissBackend::CPU;
    config.index_storage    = irt::search::IndexStorage::Disk;
    config.model_batch_size = 2;
    config.patch_size       = 14;
    config.crop_margin      = 0.1f;
    config.background_keep  = 0.25f;
    config.spatial_weight   = 0.2f;
    config.max_detail_views = 2;
    config.detail_weight    = 0.3f;

    const irt::search::RoiSearch search(config);

    EXPECT_EQ(search.config().model_name, "dinov2_vits14");
    EXPECT_EQ(search.config().feature_name, "x_norm_patchtokens");
    EXPECT_EQ(search.config().model_runtime.toString(), "onnxruntime:2");
    EXPECT_EQ(search.config().model_precision, irt::model::ModelPrecision::FP16);
    EXPECT_EQ(search.config().norm, irt::features::FeatureNorm::L2);
    EXPECT_EQ(search.config().index_storage, irt::search::IndexStorage::Disk);
    EXPECT_EQ(search.config().model_batch_size, 2U);
    EXPECT_EQ(search.config().patch_size, 14);
    EXPECT_FLOAT_EQ(search.config().crop_margin, 0.1f);
    EXPECT_FLOAT_EQ(search.config().background_keep, 0.25f);
    EXPECT_FLOAT_EQ(search.config().spatial_weight, 0.2f);
    EXPECT_EQ(search.config().max_detail_views, 2);
    EXPECT_FLOAT_EQ(search.config().detail_weight, 0.3f);
}

TEST(RoiSearchTest, ConstructorNormalizesGpuFaissStorage)
{
    irt::search::RoiSearchConfig config;
    config.exact_search  = false;
    config.model_name    = "dinov3_vits16";
    config.feature_name  = "x_norm_patchtokens";
    config.faiss_backend = irt::search::FaissBackend::GPU;
    config.index_storage = irt::search::IndexStorage::Disk;

    const irt::search::RoiSearch search(config);

    EXPECT_EQ(search.config().faiss_backend, irt::search::FaissBackend::GPU);
    EXPECT_EQ(search.config().index_storage, irt::search::IndexStorage::RAM);
}

TEST(RoiSearchTest, ConstructorRejectsInvalidConfig)
{
    irt::search::RoiSearchConfig unsupported_model;
    unsupported_model.model_name = "not_a_model";
    expectIrtExceptionCode([&] { irt::search::RoiSearch search(unsupported_model); },
                           irt::Status::ERROR_INVALID_ARGUMENT);

    irt::search::RoiSearchConfig empty_feature;
    empty_feature.feature_name = "";
    expectIrtExceptionCode([&] { irt::search::RoiSearch search(empty_feature); },
                           irt::Status::ERROR_INVALID_ARGUMENT);
}

TEST(RoiSearchTest, DefaultIndexPathUsesTimestampFaissFile)
{
    const auto path = irt::search::RoiSearch::defaultIndexPath("gallery", "wide_resnet50_2", "layer/4.out");

    EXPECT_EQ(path.parent_path().generic_string(), "gallery");
    EXPECT_EQ(path.extension().string(), ".faiss");
    EXPECT_FALSE(path.stem().empty());
    EXPECT_EQ(path.filename().string().find("wide_resnet50_2"), std::string::npos);
    EXPECT_EQ(path.filename().string().find("layer"), std::string::npos);
}

TEST(RoiSearchTest, SearchBeforeBuildThrowsInvalidOperation)
{
    irt::search::RoiSearch search;

    expectIrtExceptionCode([&] { search.search("query.jpg", {0.0f, 0.0f, 10.0f, 10.0f}); },
                           irt::Status::INVALID_OPERATION);
}

TEST(RoiSearchTest, LoadRequiresExplicitIndexFile)
{
    irt::search::RoiSearch                        search;

    expectIrtExceptionCode([&] { search.load("weights.wts", {}); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

TEST(RoiSearchTest, BuildRejectsBadItemsBeforeLoadingModel)
{
    TempDir temp;
    writeFile(temp.path() / "a.jpg");

    irt::search::RoiSearch search;
    const auto               index_path = temp.path() / "roi.faiss";

    expectIrtExceptionCode([&] { search.build("weights.wts", {}, index_path); }, irt::Status::ERROR_INVALID_ARGUMENT);

    const std::vector<irt::search::RoiSearchItem> bad_roi{
        {1, temp.path() / "a.jpg", {10.0f, 0.0f, 5.0f, 10.0f}},
    };
    expectIrtExceptionCode([&] { search.build("weights.wts", bad_roi, index_path); },
                           irt::Status::ERROR_INVALID_ARGUMENT);

    const std::vector<irt::search::RoiSearchItem> missing_image{
        {1, temp.path() / "missing.jpg", {0.0f, 0.0f, 5.0f, 10.0f}},
    };
    expectIrtExceptionCode([&] { search.build("weights.wts", missing_image, index_path); },
                           irt::Status::ERROR_INVALID_ARGUMENT);
}



TEST(RoiSearchTest, SharedLibraryCrossImageBatchAndNoRepeatedInference)
{
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
    {
        GTEST_SKIP() << "Requires real DINOv3 S16/512, dynamic batch 1..4";
    }
    const auto root = std::filesystem::temp_directory_path() / "inferrt_roi_shared_test";
    std::filesystem::create_directories(root);
    std::vector<irt::search::RoiSearchItem> items;
    for (int i = 0; i < 4; ++i)
    {
        cv::Mat image(160, 200, CV_8UC3, cv::Scalar(30 + 20 * i, 70, 120));
        cv::circle(image, {70, 70}, 15 + 5 * i, {200, 200, 200}, -1);
        auto path = root / (std::to_string(i) + ".png");
        cv::imwrite(path.string(), image);
        items.push_back({100 + i, path, {20, 20, 140, 140}});
    }

    irt::search::RoiSearchConfig config;
    config.model_batch_size = 4;
    irt::search::RoiSearch library(config);
    library.build(weights, items, root / "shared.faiss");
    auto built = library.featureWorkStats();
    ASSERT_TRUE(built.available);
    EXPECT_EQ(built.decoded_images, 4U);
    EXPECT_EQ(built.encoded_views, 4U);
    EXPECT_EQ(built.forward_batches, 1U);

    library.searchByRoiId(100, 2);
    library.repeatSearch(3);

    auto polygon = items[0];
    polygon.polygon = {{20,20}, {140,20}, {140,140}, {20,140}};
    const auto hits = library.search(polygon, 2);
    ASSERT_EQ(hits.size(), 2U);
    EXPECT_EQ(hits[0].roi_id, items[0].roi_id);
    EXPECT_NEAR(hits[0].score, 1.0f, 1e-3f);
    EXPECT_EQ(library.featureWorkStats().encoded_views, built.encoded_views + 1);
    EXPECT_EQ(library.featureWorkStats().decoded_images, built.decoded_images + 1);
    EXPECT_EQ(library.featureWorkStats().forward_batches, built.forward_batches + 1);

    config.preprocess_backend = irt::PreprocessBackend::CUDA;
    irt::search::RoiSearch gpu_query(config);
    gpu_query.load(weights, root / "shared.faiss");
    const auto device_hits = gpu_query.search(polygon, 2);
    ASSERT_EQ(device_hits.size(), hits.size());
    EXPECT_EQ(device_hits.front().roi_id, hits.front().roi_id);
    EXPECT_NEAR(device_hits.front().score, hits.front().score, 1e-3f);

    // Re-open in the same object with an unusable weights path. Cached-vector operations
    // must still succeed; a hidden attempt to construct a model would fail this test.
    library.load(root / "deliberately_missing.wts", root / "shared.faiss");
    EXPECT_FALSE(std::filesystem::exists(root / "deliberately_missing.wts"));
    EXPECT_EQ(library.searchByRoiId(100, 2).size(), 2U);
    EXPECT_EQ(library.repeatSearch(3).size(), 3U);
    EXPECT_EQ(library.featureWorkStats().forward_batches, 0U);
    EXPECT_EQ(library.featureWorkStats().decoded_images, 0U);

    std::filesystem::remove_all(root);
}

TEST(RoiSearchTest, DiskIndexAndRelativeSidecarRemainQueryableAfterMove)
{
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires real DINOv3 S16 weights";
    TempDir    temp;
    const auto image = temp.path() / "image.png";
    cv::Mat    pixels(128, 192, CV_8UC3);
    cv::RNG(91).fill(pixels, cv::RNG::UNIFORM, 0, 256);
    ASSERT_TRUE(cv::imwrite(image.string(), pixels));
    using namespace irt::search;
    RoiSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    config.index_storage = IndexStorage::Disk;
    config.exact_search  = false;
    const auto dir       = temp.path() / "original";
    fs::create_directory(dir);
    const std::vector<RoiSearchItem> items{
        {7, image,    {10, 10, 58, 64}},
        {9, image, {100, 30, 160, 100}}
    };
    int64_t first;
    {
        RoiSearch built(config);
        built.build(weights, items, dir / "roi.faiss");
        auto hits = built.search(items.front(), 1);
        ASSERT_EQ(hits.size(), 1u);
        first = hits.front().roi_id;
    }
    auto manifest = irt::util::loadJsonManifest(dir / "roi.manifest.json");
    EXPECT_EQ(irt::util::manifestValue(manifest, "ivf_data_file"), "roi.faiss.ivfdata");
    const auto moved = temp.path() / "moved";
    fs::rename(dir, moved);
    RoiSearch reader(config);
    reader.load(weights, moved / "roi.faiss");
    auto hits = reader.search(items.front(), 1);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits.front().roi_id, first);
}
