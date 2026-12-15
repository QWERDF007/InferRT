/**
 * @file TestRoiSearch.cpp
 * @brief ``RoiSearch`` API 与输入校验单元测试。
 */

#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Status.h>
#include <inferrt/search/RoiSearch.hpp>
#include <faiss/IndexFlat.h>
#include <inferrt/util/FileManifest.hpp>

namespace irt::search {
INFERRT_SEARCH_API std::vector<RoiSearchResult> searchRows(const faiss::Index &index, const std::vector<int64_t> &ids,
                                                           const float *query, int top_k);
} // namespace irt::search
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <type_traits>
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
    expectIrtExceptionCode([&] { irt::search::RoiSearch search(empty_feature); }, irt::Status::ERROR_INVALID_ARGUMENT);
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
    irt::search::RoiSearch search;

    expectIrtExceptionCode([&] { search.load("weights.wts", {}); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

TEST(RoiSearchTest, BuildRejectsBadItemsBeforeLoadingModel)
{
    TempDir temp;
    writeFile(temp.path() / "a.jpg");

    irt::search::RoiSearch search;
    const auto             index_path = temp.path() / "roi.faiss";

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
    TempDir                                 temp;
    const auto                             &root = temp.path();
    std::vector<irt::search::RoiSearchItem> items;
    for (int i = 0; i < 4; ++i)
    {
        cv::Mat image(160, 200, CV_8UC3, cv::Scalar(30 + 20 * i, 70, 120));
        cv::circle(image, {70, 70}, 15 + 5 * i, {200, 200, 200}, -1);
        auto path = root / (std::to_string(i) + ".png");
        cv::imwrite(path.string(), image);
        items.push_back({
            100 + i,
            path,
            {20, 20, 140, 140}
        });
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

    const auto a = library.encodeByRoiId(100);
    const auto b = library.encodeByRoiId(103);
    ASSERT_EQ(library.search(a, 1).at(0).roi_id, 100);
    ASSERT_EQ(library.search(b, 1).at(0).roi_id, 103);
    ASSERT_EQ(library.search(a, 3).at(0).roi_id, 100);
    auto concurrent = std::async(std::launch::async, [&] { return library.search(a, 2); });
    EXPECT_EQ(library.search(b, 2).at(0).roi_id, 103);
    EXPECT_EQ(concurrent.get().at(0).roi_id, 100);
    EXPECT_THROW(library.load(weights, root / "missing.faiss"), irt::Exception);
    EXPECT_EQ(library.search(a, 1).at(0).roi_id, 100);

    auto polygon    = items[0];
    polygon.polygon = {
        { 20,  20},
        {140,  20},
        {140, 140},
        { 20, 140}
    };
    const auto query = library.encode(polygon);
    const auto hits  = library.search(query, 2);
    EXPECT_EQ(library.search(query, 3).size(), 3U);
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
    EXPECT_EQ(library.search(a, 3).front().roi_id, 100);
    EXPECT_EQ(library.search(query, 3).front().roi_id, 100);
    EXPECT_EQ(library.search(library.encodeByRoiId(100), 3).size(), 3U);
    EXPECT_EQ(library.featureWorkStats().forward_batches, 0U);
    EXPECT_EQ(library.featureWorkStats().decoded_images, 0U);
}

TEST(RoiSearchTest, OfflineQuerySurvivesSourceAndUsesDestinationIds)
{
    const auto *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 S16 weights";
    using namespace irt::search;
    TempDir    temp;
    const auto path = temp.path() / "sample.png";
    cv::Mat    image(160, 320, CV_8UC3);
    cv::RNG(42).fill(image, cv::RNG::UNIFORM, 0, 256);
    ASSERT_TRUE(cv::imwrite(path.string(), image));
    std::vector<RoiSearchItem> rows{
        {10, path,  {10, 10, 130, 130}},
        {20, path, {180, 20, 305, 150}}
    };
    RoiSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    const auto query     = [&]
    {
        RoiSearch source(config);
        source.build(weights, rows, temp.path() / "a.faiss");
        return source.encodeByRoiId(20);
    }();
    rows[1].roi_id = 42;
    RoiSearch  target;
    const auto index = temp.path() / "b.faiss";
    target.build(weights, rows, index);
    target.load(temp.path() / "offline.wts", index);
    EXPECT_EQ(target.search(query, 1).at(0).roi_id, 42);
    auto vectors = target.copyExactFeatures();
    EXPECT_EQ(vectors.ids, (std::vector<int64_t>{10, 42}));
    EXPECT_EQ(vectors.dimension, target.featureDim());
    ASSERT_EQ(vectors.values.size(), 2U * vectors.dimension);
    std::fill(vectors.values.begin(), vectors.values.end(), 0.f);
    EXPECT_EQ(target.searchByRoiId(42, 1).at(0).roi_id, 42);
    EXPECT_EQ(target.featureWorkStats().forward_batches, 0U);
    config.crop_margin = std::nextafter(config.crop_margin, 1.f);
    RoiSearch incompatible(config);
    EXPECT_THROW(incompatible.load(weights, index), irt::Exception);
    incompatible.build(weights, rows, temp.path() / "c.faiss");
    EXPECT_THROW(incompatible.search(query, 1), irt::Exception);
}

TEST(RoiSearchTest, QueriesAndPathsRemainValidAcrossConcurrentLoads)
{
    using namespace irt::search;
    RoiSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    RoiSearch library(config);
    ASSERT_FALSE(std::is_reference_v<decltype(library.indexPath())>);
    const auto *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 S16 weights";
    TempDir                    temp;
    const auto                 a      = temp.path() / "a.faiss";
    const auto                 b      = temp.path() / "b.faiss";
    const auto                 sample = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    std::vector<RoiSearchItem> items{
        {7, sample / "bus.jpg", {20, 20, 160, 160}},
        {8, sample / "dog.jpg", {10, 10, 170, 170}}
    };
    library.build(weights, items, a);
    const auto &original = library.indexPath();
    const auto  query    = library.encodeByRoiId(7);
    std::swap(items[0].roi_id, items[1].roi_id);
    library.build(weights, items, b);
    EXPECT_EQ(original, a);
    EXPECT_EQ(library.search(query, 1).at(0).roi_id, 8);
    std::atomic<bool> done{false};
    auto              reader = std::async(std::launch::async,
                                          [&]
                                          {
                                 do
                                 {
                                     if (library.searchByRoiId(7, 1).at(0).roi_id != 7)
                                         return false;
                                     auto path = library.indexPath();
                                     if (path != a && path != b)
                                         return false;
                                 }
                                 while (!done.load());
                                 return true;
                             });
    try
    {
        for (int i = 0; i < 40; ++i) library.load({}, i % 2 ? b : a);
    }
    catch (...)
    {
        done = true;
        throw;
    }
    done = true;
    EXPECT_TRUE(reader.get());
}

TEST(RoiSearchTest, CancelledPublicationPreservesOfflineReadersAndDiskState)
{
    const auto *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 S16 weights";
    using namespace irt::search;
    TempDir         temp;
    const auto      index = temp.path() / "gallery.faiss";
    const auto      image = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics/bus.jpg";
    RoiSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    RoiSearch                  writer(config), pinned(config), reopened(config);
    std::vector<RoiSearchItem> rows{
        {17, image, {12, 12, 148, 148}}
    };
    writer.build(weights, rows, index);
    const auto offline = temp.path() / "missing.wts";
    pinned.load(offline, index);
    const auto query    = pinned.encodeByRoiId(17);
    rows.front().roi_id = 23;
    const auto cancel   = [&](const RoiSearchBuildProgress &event)
    {
        if (event.stage == ImageSearchBuildStage::BuildingIndex && event.processed_count == event.total_count)
        {
            EXPECT_EQ(writer.search(query, 1).at(0).roi_id, 17);
            throw std::runtime_error("cancel");
        }
    };
    EXPECT_THROW(writer.build(weights, rows, index, cancel), std::runtime_error);
    reopened.load(offline, index);
    EXPECT_EQ(reopened.searchByRoiId(17, 1).at(0).roi_id, 17);
    writer.buildOrLoad(weights, rows, index);
    EXPECT_EQ(writer.indexPath(), index);
    EXPECT_EQ(writer.search(query, 1).at(0).roi_id, 23);
    EXPECT_EQ(pinned.search(query, 1).at(0).roi_id, 17);
    EXPECT_TRUE(fs::exists(index / "CURRENT"));
}

static fs::path roiPayload(const fs::path &root)
{
    std::string name;
    std::getline(std::ifstream(root / "CURRENT", std::ios::binary), name);
    return root / name / "index.faiss";
}

TEST(RoiSearchTest, ReplacingGeometryWithoutChangingIdsRebuildsIndex)
{
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Requires DINOv3 S16 weights";
    TempDir     temp;
    const auto &root  = temp.path();
    const auto  path  = root / "sample.png";
    const auto  index = root / "geometry.faiss";
    cv::Mat     image(160, 320, CV_8UC3, cv::Scalar(30, 70, 120));
    cv::circle(image, {80, 80}, 30, {200, 200, 200}, -1);
    cv::rectangle(image, {205, 35, 70, 90}, {20, 230, 20}, -1);
    ASSERT_TRUE(cv::imwrite(path.string(), image));
    std::vector<irt::search::RoiSearchItem> items{
        {100, path,  {20, 20, 140, 140}},
        {101, path, {180, 20, 300, 140}}
    };
    irt::search::RoiSearch gallery;
    gallery.build(weights, items, index);
    std::swap(items[0].roi, items[1].roi);
    gallery.buildOrLoad(weights, items, index);
    EXPECT_EQ(gallery.search(items[0], 1).at(0).roi_id, 100);
    gallery.buildOrLoad(weights, items, index);
    EXPECT_EQ(gallery.featureWorkStats().forward_batches, 0U);
    const auto prior         = gallery.encodeByRoiId(100);
    const auto path_manifest = irt::util::manifestPathForDataFile(roiPayload(index));
    auto       manifest      = irt::util::loadJsonManifest(path_manifest);
    auto       incomplete    = manifest;
    incomplete.erase("roi.0.source");
    irt::util::writeJsonManifest(path_manifest, {incomplete.begin(), incomplete.end()});
    EXPECT_THROW(gallery.load(weights, index), irt::Exception);
    for (const auto &bad : {"100", "101junk", "102"})
    {
        manifest["roi.1.id"] = bad;
        irt::util::writeJsonManifest(path_manifest, {manifest.begin(), manifest.end()});
        EXPECT_THROW(gallery.load(weights, index), irt::Exception);
        EXPECT_EQ(gallery.search(prior, 1).at(0).roi_id, 100);
    }
    items[1].roi_id = items[0].roi_id;
    EXPECT_THROW(gallery.build(weights, items, index), irt::Exception);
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
    const auto other = temp.path() / "other.png";
    cv::RNG(42).fill(pixels, cv::RNG::UNIFORM, 0, 256);
    ASSERT_TRUE(cv::imwrite(other.string(), pixels));
    const std::vector<RoiSearchItem> items{
        {7, image,    {10, 10, 58, 64}},
        {8, other,    {25, 20, 94, 88}},
        {9, image, {100, 30, 160, 100}}
    };
    int64_t first;
    {
        RoiSearch built(config);
        built.build(weights, items, dir / "roi.faiss");
        EXPECT_THROW(built.copyExactFeatures(), irt::Exception);
        EXPECT_EQ(built.featureWorkStats().decoded_images, 2U);
        for (const auto &item : items) EXPECT_EQ(built.search(item, 1).at(0).roi_id, item.roi_id);
        auto hits = built.search(items.front(), 1);
        ASSERT_EQ(hits.size(), 1u);
        first = hits.front().roi_id;
    }
    auto manifest = irt::util::loadJsonManifest(irt::util::manifestPathForDataFile(roiPayload(dir / "roi.faiss")));
    EXPECT_EQ(irt::util::manifestValue(manifest, "ivf_data_file"), "index.faiss.ivfdata");
    const auto moved = temp.path() / "moved";
    fs::rename(dir, moved);
    RoiSearch reader(config);
    reader.load(weights, moved / "roi.faiss");
    auto hits = reader.search(items.front(), 1);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits.front().roi_id, first);
    const auto copy = temp.path() / "damaged.faiss";
    fs::copy(moved / "roi.faiss", copy, fs::copy_options::recursive);
    const auto payload = roiPayload(copy);
    std::ofstream(payload.string() + ".ivfdata", std::ios::binary | std::ios::app).put('x');
    EXPECT_THROW(reader.load(weights, copy), irt::Exception);
    EXPECT_EQ(reader.search(items.front(), 1).at(0).roi_id, first);
}

TEST(RoiSearchTest, FiltersNonFiniteScoresFromSearchRows)
{
    faiss::IndexFlatIP index(2);
    const float          vectors[] = {
        std::numeric_limits<float>::quiet_NaN(), 0.0f,
        1.0f, 0.0f,
        std::numeric_limits<float>::infinity(), 0.0f,
    };
    index.add(3, vectors);
    const std::vector<int64_t> ids{10, 20, 30};
    const float                query[]{1.0f, 0.0f};
    const auto                 hits = irt::search::searchRows(index, ids, query, 3);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].roi_id, 20);
    EXPECT_TRUE(std::isfinite(hits[0].score));
}
