#include "../packaging/component_consumer/RgbGraph.hpp"

#include <gtest/gtest.h>
#include <inferrt/search/ImageGallery.hpp>
#include <inferrt/search/RoiGallery.hpp>

#include <opencv2/core.hpp>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

struct TempDirGuard
{
    std::filesystem::path dir;
    explicit TempDirGuard(std::string name)
        : dir(std::filesystem::temp_directory_path() / std::move(name))
    {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard()
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::shared_ptr<irt::features::ImageFeatureEncoder> makeRgbEncoder(const std::filesystem::path &onnx_path,
                                                                  const char *runtime_spec)
{
    auto cfg             = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    cfg.model_runtime    = irt::model::ModelRuntime::parse(runtime_spec);
    cfg.model_precision  = irt::model::ModelPrecision::FP32;
    cfg.model_batch_size = 4;
    return std::make_shared<irt::features::ImageFeatureEncoder>(cfg, onnx_path);
}

} // namespace

TEST(ImageGalleryTest, SupportsAtomicAddInterleavedQueriesConcurrencyAndPersistence)
{
    TempDirGuard tmp("inferrt_test_image_gallery");
    const auto   graph = tmp.dir / "rgb.onnx";
    writeRgbGraph(graph);

    auto encoder = makeRgbEncoder(graph, "tensorrt:0");
    auto other   = makeRgbEncoder(graph, "tensorrt:0");

    irt::search::ImageGallery gallery_a(encoder);
    irt::search::ImageGallery gallery_b(encoder);
    EXPECT_EQ(gallery_a.size(), 0U);

    const cv::Mat red(48, 48, CV_8UC3, cv::Scalar(10, 10, 230));
    const cv::Mat green(48, 48, CV_8UC3, cv::Scalar(10, 230, 10));
    const cv::Mat blue(48, 48, CV_8UC3, cv::Scalar(230, 10, 10));

    gallery_a.add(std::vector<cv::Mat>{red, green}, std::vector<int64_t>{10, 20});
    gallery_b.add(std::vector<cv::Mat>{green, blue}, std::vector<int64_t>{200, 300});
    EXPECT_EQ(gallery_a.size(), 2U);
    EXPECT_EQ(gallery_b.size(), 2U);

    // Failed atomic batch (duplicate ID inside batch or already present) must leave size unchanged.
    EXPECT_THROW(gallery_a.add(std::vector<cv::Mat>{blue, blue}, std::vector<int64_t>{30, 10}), irt::Exception);
    EXPECT_THROW(gallery_a.add(std::vector<cv::Mat>{blue, blue}, std::vector<int64_t>{30, 30}), irt::Exception);
    EXPECT_EQ(gallery_a.size(), 2U);

    // Reusable Query across A / B / A without implicit state leakage.
    const auto query_red = gallery_a.encode(red);
    const auto hits_a1   = gallery_a.search(query_red, 2);
    const auto hits_b    = gallery_b.search(query_red, 2);
    const auto hits_a2   = gallery_a.search(query_red, 2);
    ASSERT_EQ(hits_a1.size(), 2U);
    EXPECT_EQ(hits_a1[0].image_id, 10);
    ASSERT_EQ(hits_b.size(), 2U);
    EXPECT_EQ(hits_a2.size(), 2U);
    EXPECT_EQ(hits_a2[0].image_id, 10);
    EXPECT_NEAR(hits_a2[0].score, hits_a1[0].score, 1e-6f);

    // Search batch matches single search.
    const auto batch_hits = gallery_a.searchBatch(std::vector<cv::Mat>{green, red}, 1);
    ASSERT_EQ(batch_hits.size(), 2U);
    EXPECT_EQ(batch_hits[0].at(0).image_id, 20);
    EXPECT_EQ(batch_hits[1].at(0).image_id, 10);

    // Concurrent reads alongside write.
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t)
    {
        readers.emplace_back([&]
        {
            for (int iter = 0; iter < 20; ++iter)
            {
                const auto r = gallery_a.search(query_red, 1);
                ASSERT_FALSE(r.empty());
                EXPECT_TRUE(r[0].image_id == 10 || r[0].image_id == 30);
            }
        });
    }
    gallery_a.add(blue, 30);
    for (auto &th : readers)
        th.join();
    EXPECT_EQ(gallery_a.size(), 3U);

    // Persistence roundtrip + corrupt file load preserves existing active gallery.
    const auto saved = tmp.dir / "whole.index";
    gallery_a.save(saved);

    irt::search::ImageGallery reloaded(other);
    reloaded.load(saved);
    EXPECT_EQ(reloaded.size(), 3U);
    EXPECT_EQ(reloaded.search(blue, 1).at(0).image_id, 30);

    const auto corrupt = tmp.dir / "corrupt.index";
    std::ofstream(corrupt) << "not-a-gallery";
    EXPECT_THROW(reloaded.load(corrupt), irt::Exception);
    EXPECT_EQ(reloaded.size(), 3U);
    EXPECT_EQ(reloaded.search(blue, 1).at(0).image_id, 30);

    // RoiGallery::size() tracks committed crops.
    irt::search::RoiGallery rois(encoder);
    EXPECT_EQ(rois.size(), 0U);
    rois.add(red, std::vector<cv::Rect>{{0, 0, 32, 32}}, std::vector<int64_t>{1});
    EXPECT_EQ(rois.size(), 1U);
}
