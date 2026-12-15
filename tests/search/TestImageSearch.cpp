/**
 * @file TestImageSearch.cpp
 * @brief ``ImageSearch`` 与 CPU 磁盘 Faiss 索引的单元测试。
 */

#include "ImageSearchFaissIndex.hpp"

#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFPQ.h>
#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Status.h>
#include <inferrt/search/ImageSearch.hpp>
#include <inferrt/util/FileManifest.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

/**
 * @brief 自动清理的临时目录，避免测试文件污染仓库。
 */
class TempDir
{
public:
    /**
     * @brief 创建唯一临时目录。
     */
    TempDir()
    {
        static std::atomic<int> counter{0};
        path_
            = fs::temp_directory_path()
            / fs::path("inferrt_image_search_test_" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
        fs::create_directories(path_);
    }

    /**
     * @brief 析构时递归删除临时目录。
     */
    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    /**
     * @brief 获取临时目录路径。
     * @return 临时目录路径。
     */
    const fs::path &path() const noexcept
    {
        return path_;
    }

    /** @brief 禁止拷贝构造。 */
    TempDir(const TempDir &) = delete;
    /** @brief 禁止拷贝赋值。 */
    TempDir &operator=(const TempDir &) = delete;

private:
    fs::path path_; ///< 临时目录绝对路径。
};

/**
 * @brief 写入一个简单测试文件。
 * @param path 文件路径。
 */
void writeFile(const fs::path &path)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path) << "x";
}

/**
 * @brief 断言调用抛出 InferRT 异常且错误码符合预期。
 * @tparam Fn 可调用对象类型。
 * @param fn 待执行调用。
 * @param expected_code 期望错误码。
 */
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

/**
 * @brief 默认构造应使用约定模型和特征名，且初始状态不可搜索。
 */
TEST(ImageSearchTest, DefaultConstructsNotReadySearcher)
{
    const irt::search::ImageSearch search;

    EXPECT_EQ(search.config().model_name, irt::search::ImageSearch::kDefaultModelName);
    EXPECT_EQ(search.config().feature_name, irt::search::ImageSearch::kDefaultFeatureName);
    EXPECT_FALSE(search.isReady());
    EXPECT_TRUE(search.indexPath().empty());
    EXPECT_TRUE(search.galleryIds().empty());
    EXPECT_EQ(search.featureDim(), 0);
    EXPECT_EQ(search.config().preprocess_backend, irt::features::PreprocessBackend::CPU);
    EXPECT_EQ(search.config().model_runtime, irt::model::ModelRuntime{});
    EXPECT_EQ(search.config().model_precision, irt::model::ModelPrecision::FP16);
    EXPECT_EQ(search.config().norm, irt::features::FeatureNorm::L2);
    EXPECT_EQ(search.config().faiss_backend, irt::search::FaissBackend::GPU);
    EXPECT_EQ(search.config().index_storage, irt::search::IndexStorage::RAM);
    EXPECT_EQ(search.config().model_batch_size, irt::features::kDefaultFeatureModelBatchSize);
    EXPECT_EQ(search.config().preprocess.input_width, 0);
    EXPECT_EQ(search.config().preprocess.input_height, 0);
    EXPECT_EQ(search.config().preprocess.input_channels, 3);
}

TEST(ImageSearchTest, PreprocessSpecIsValidatedAsPartOfFeatureConfig)
{
    irt::search::ImageSearchConfig config;
    EXPECT_NO_THROW((void)irt::search::ImageSearch(config));

    config.preprocess.input_width = 224;
    config.preprocess.input_height = 224;
    config.preprocess.input_channels = 1;
    config.preprocess.src_color = irt::ColorFormat::GRAY;
    config.preprocess.dst_color = irt::ColorFormat::GRAY;
    config.preprocess.mean = {0.0F};
    config.preprocess.stddev = {1.0F};
    EXPECT_NO_THROW((void)irt::search::ImageSearch(config));

    config.preprocess.stddev = {0.0F};
    EXPECT_THROW((void)irt::search::ImageSearch(config), irt::Exception);
}

/**
 * @brief ImageSearch config 应允许选择 CPU 后端和特征归一化策略。
 */
TEST(ImageSearchTest, ConstructorStoresConfig)
{
    irt::search::ImageSearchConfig config;
    config.model_name            = "resnet18";
    config.feature_name          = "layer4";
    config.model_runtime         = irt::model::ModelRuntime::parse("openvino:2");
    config.model_precision       = irt::model::ModelPrecision::FP16;
    config.norm                  = irt::features::FeatureNorm::L1;
    config.faiss_backend         = irt::search::FaissBackend::CPU;
    config.index_storage         = irt::search::IndexStorage::Disk;
    config.model_batch_size      = 3;

    const irt::search::ImageSearch search(config);

    EXPECT_EQ(search.config().model_name, "resnet18");
    EXPECT_EQ(search.config().feature_name, "layer4");
    EXPECT_EQ(search.config().model_runtime.toString(), "openvino:2");
    EXPECT_EQ(search.config().model_precision, irt::model::ModelPrecision::FP16);
    EXPECT_EQ(search.config().preprocess_backend, irt::features::PreprocessBackend::CPU);
    EXPECT_EQ(search.config().norm, irt::features::FeatureNorm::L1);
    EXPECT_EQ(search.config().faiss_backend, irt::search::FaissBackend::CPU);
    EXPECT_EQ(search.config().index_storage, irt::search::IndexStorage::Disk);
    EXPECT_EQ(search.config().model_batch_size, 3U);

    config.norm = irt::features::FeatureNorm::None;
    const irt::search::ImageSearch default_search(config);

    EXPECT_EQ(default_search.config().model_name, irt::search::ImageSearch::kDefaultModelName);
    EXPECT_EQ(default_search.config().feature_name, irt::search::ImageSearch::kDefaultFeatureName);
    EXPECT_EQ(default_search.config().model_runtime.toString(), "openvino:2");
    EXPECT_EQ(default_search.config().model_precision, irt::model::ModelPrecision::FP16);
    EXPECT_EQ(default_search.config().norm, irt::features::FeatureNorm::None);
    EXPECT_EQ(default_search.config().index_storage, irt::search::IndexStorage::Disk);
    EXPECT_EQ(default_search.config().model_batch_size, 3U);
}

/**
 * @brief TensorRT 图像检索配置应允许设置特征提取模型 batch。
 */
TEST(ImageSearchTest, ConstructorStoresTensorRtModelBatchSize)
{
    irt::search::ImageSearchConfig config;
    config.model_name       = "resnet18";
    config.feature_name     = "layer4";
    config.model_batch_size = 4;

    const irt::search::ImageSearch search(config);

    EXPECT_EQ(search.config().model_batch_size, 4U);
}

/**
 * @brief ImageSearch config 应允许选择 ONNX Runtime 图后端。
 */
TEST(ImageSearchTest, ConstructorAcceptsOnnxRuntimeBackend)
{
    irt::search::ImageSearchConfig config;
    config.model_name    = "resnet18";
    config.feature_name  = "layer4";
    config.model_runtime = irt::model::ModelRuntime::parse("onnxruntime:cpu");

    const irt::search::ImageSearch search(config);

    EXPECT_EQ(search.config().model_runtime.toString(), "onnxruntime:cpu");
    EXPECT_FALSE(search.isReady());
}

/**
 * @brief TensorRT 特征提取后端需要 GPU 设备。
 */
TEST(ImageSearchTest, ConstructorRejectsTensorRtCpuDevice)
{
    irt::search::ImageSearchConfig config;
    config.model_name    = "resnet18";
    config.feature_name  = "layer4";
    expectIrtExceptionCode(
        [&]
        {
            config.model_runtime = irt::model::ModelRuntime::parse("tensorrt:cpu");
            irt::search::ImageSearch search(config);
        },
        irt::Status::ERROR_NOT_IMPLEMENTED);
}

/**
 * @brief GPU 预处理应作为有效配置进入图像搜索流程。
 */
TEST(ImageSearchTest, ConstructorAcceptsGpuPreprocessConfiguration)
{
    irt::search::ImageSearchConfig config;
    config.model_name         = "resnet18";
    config.feature_name       = "layer4";
    config.preprocess_backend  = irt::features::PreprocessBackend::CUDA;
    config.preprocess.backend  = irt::PreprocessBackend::CUDA;

    EXPECT_NO_THROW({
        const irt::search::ImageSearch search(config);
        EXPECT_EQ(search.config().preprocess_backend, irt::features::PreprocessBackend::CUDA);
    });
}

/**
 * @brief GPU Faiss 后端应可通过 config 启用，实际资源在 buildOrLoad 时创建。
 */
TEST(ImageSearchTest, ConstructorAcceptsGpuFaissBackend)
{
    irt::search::ImageSearchConfig config;
    config.model_name    = "resnet18";
    config.feature_name  = "layer4";
    config.faiss_backend = irt::search::FaissBackend::GPU;
    config.index_storage = irt::search::IndexStorage::Disk;

    const irt::search::ImageSearch search(config);

    EXPECT_EQ(search.config().faiss_backend, irt::search::FaissBackend::GPU);
    EXPECT_EQ(search.config().index_storage, irt::search::IndexStorage::RAM);
    EXPECT_FALSE(search.isReady());
}

/**
 * @brief 模型推理 batch 必须为正数。
 */
TEST(ImageSearchTest, ConstructorRejectsZeroModelBatchSize)
{
    irt::search::ImageSearchConfig config;
    config.model_name       = "resnet18";
    config.feature_name     = "layer4";
    config.model_batch_size = 0;

    expectIrtExceptionCode([&] { irt::search::ImageSearch search(config); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief 图后端也应保留用户配置的模型 batch，实际动态性在加载图模型时校验。
 */
TEST(ImageSearchTest, ConstructorStoresGraphBackendModelBatchSize)
{
    const std::vector<irt::model::ModelRuntime::Backend> graph_backends{
        irt::model::ModelRuntime::Backend::ONNXRuntime,
        irt::model::ModelRuntime::Backend::OpenVINO,
    };

    for (const auto backend : graph_backends)
    {
        irt::search::ImageSearchConfig config;
        config.model_name       = "resnet18";
        config.feature_name     = "layer4";
        config.model_runtime    = {backend, irt::model::ModelRuntime::Device::CPU};
        config.model_batch_size = 2;

        const irt::search::ImageSearch search(config);

        EXPECT_EQ(search.config().model_runtime.backend(), backend);
        EXPECT_EQ(search.config().model_batch_size, 2U);
        EXPECT_FALSE(search.isReady());
    }
}

/**
 * @brief DINOv2/DINOv3 可直接使用归一化 CLS token 作为图像检索向量。
 */
TEST(ImageSearchTest, ConstructorAcceptsDinoBackbonesForClsTokenSearch)
{
    irt::search::ImageSearchConfig dinov2_config;
    dinov2_config.model_name   = "dinov2_vits14";
    dinov2_config.feature_name = "x_norm_clstoken";
    const irt::search::ImageSearch dinov2(dinov2_config);

    irt::search::ImageSearchConfig dinov3_config;
    dinov3_config.model_name   = "dinov3_vitb16";
    dinov3_config.feature_name = "x_norm_clstoken";
    const irt::search::ImageSearch dinov3(dinov3_config);

    EXPECT_EQ(dinov2.config().model_name, "dinov2_vits14");
    EXPECT_EQ(dinov2.config().feature_name, "x_norm_clstoken");
    EXPECT_FALSE(dinov2.isReady());

    EXPECT_EQ(dinov3.config().model_name, "dinov3_vitb16");
    EXPECT_EQ(dinov3.config().feature_name, "x_norm_clstoken");
    EXPECT_FALSE(dinov3.isReady());
}

/**
 * @brief ImageSearch 应识别常见图片扩展名，并忽略大小写。
 */
TEST(ImageSearchTest, IsImageFileAcceptsKnownExtensions)
{
    EXPECT_TRUE(irt::search::ImageSearch::isImageFile("a.jpg"));
    EXPECT_TRUE(irt::search::ImageSearch::isImageFile("a.JPEG"));
    EXPECT_TRUE(irt::search::ImageSearch::isImageFile("a.png"));
    EXPECT_TRUE(irt::search::ImageSearch::isImageFile("a.bmp"));
    EXPECT_TRUE(irt::search::ImageSearch::isImageFile("a.webp"));
    EXPECT_TRUE(irt::search::ImageSearch::isImageFile("dir.with.dot/a.jpg"));
    EXPECT_FALSE(irt::search::ImageSearch::isImageFile("a.txt"));
    EXPECT_FALSE(irt::search::ImageSearch::isImageFile("no_extension"));
    EXPECT_FALSE(irt::search::ImageSearch::isImageFile(".jpg"));
}

/**
 * @brief 默认索引路径使用图库目录下的时间戳文件名。
 */
TEST(ImageSearchTest, DefaultIndexPathUsesTimestampFileName)
{
    const auto path = irt::search::ImageSearch::defaultIndexPath("gallery", "wide_resnet50_2", "layer/4.out");

    EXPECT_EQ(path.parent_path().generic_string(), "gallery");
    EXPECT_EQ(path.extension().string(), ".faiss");
    EXPECT_FALSE(path.stem().empty());
    EXPECT_EQ(path.filename().string().find("wide_resnet50_2"), std::string::npos);
    EXPECT_EQ(path.filename().string().find("layer"), std::string::npos);
}

/**
 * @brief 图像检索配置应拒绝未知模型精度。
 */
TEST(ImageSearchTest, ConstructorRejectsInvalidModelPrecision)
{
    irt::search::ImageSearchConfig config;
    config.model_precision = static_cast<irt::model::ModelPrecision>(99);

    expectIrtExceptionCode([&] { irt::search::ImageSearch search(config); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

TEST(ImageSearchTest, ConstructorRejectsInvalidModelRuntime)
{
    irt::search::ImageSearchConfig config;

    expectIrtExceptionCode(
        [&]
        {
            config.model_runtime = irt::model::ModelRuntime::parse("cuda:-1");
            irt::search::ImageSearch search(config);
        },
        irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief DINO 模型和特征名不再写入默认索引文件名。
 */
TEST(ImageSearchTest, DefaultIndexPathOmitsDinoFeatureNames)
{
    const auto cls_path   = irt::search::ImageSearch::defaultIndexPath("gallery", "dinov3_vitb16", "x_norm_clstoken");
    const auto block_path = irt::search::ImageSearch::defaultIndexPath("gallery", "dinov2_vits14", "blocks.11");

    EXPECT_EQ(cls_path.parent_path().generic_string(), "gallery");
    EXPECT_EQ(block_path.parent_path().generic_string(), "gallery");
    EXPECT_EQ(cls_path.extension().string(), ".faiss");
    EXPECT_EQ(block_path.extension().string(), ".faiss");
    EXPECT_EQ(cls_path.filename().string().find("dinov3"), std::string::npos);
    EXPECT_EQ(block_path.filename().string().find("blocks"), std::string::npos);
}

/**
 * @brief RAM 模式应使用内存 IVF-PQ 压缩索引，而不是 Flat 全量浮点索引。
 */
TEST(ImageSearchTest, RamIndexUsesInMemoryIvfPqCompression)
{
    constexpr int    feature_dim  = 16;
    constexpr size_t vector_count = 64;

    std::vector<float> features(vector_count * feature_dim, 0.0f);
    for (size_t row = 0; row < vector_count; ++row)
    {
        features[row * feature_dim + (row % feature_dim)] = 1.0f;
        features[row * feature_dim + ((row * 3 + 1) % feature_dim)] += 0.25f;
    }

    auto load_feature = [&](size_t row)
    {
        const auto begin = features.begin() + static_cast<std::ptrdiff_t>(row * feature_dim);
        return std::vector<float>(begin, begin + feature_dim);
    };

    auto index = irt::search::priv::buildRamIvfPqIndex(vector_count, feature_dim, 16, load_feature);
    ASSERT_TRUE(index);
    EXPECT_EQ(index->ntotal, static_cast<faiss::idx_t>(vector_count));
    EXPECT_EQ(index->metric_type, faiss::METRIC_INNER_PRODUCT);

    auto *ivfpq = dynamic_cast<faiss::IndexIVFPQ *>(index.get());
    ASSERT_NE(ivfpq, nullptr);
    EXPECT_LT(ivfpq->code_size, static_cast<size_t>(feature_dim) * sizeof(float));
    EXPECT_GE(ivfpq->nprobe, 1U);

    auto                      query = load_feature(0);
    std::vector<float>        distances(3);
    std::vector<faiss::idx_t> labels(3);
    index->search(1, query.data(), static_cast<faiss::idx_t>(labels.size()), distances.data(), labels.data());
    EXPECT_GE(labels[0], 0);
}

/**
 * @brief RAM IVF-PQ build reports vector-add batches through the unified index-build stage.
 */
TEST(ImageSearchTest, RamIndexBuildReportsBatchProgress)
{
    constexpr int    feature_dim  = 16;
    constexpr size_t vector_count = 17;

    std::vector<float> features(vector_count * feature_dim, 0.0f);
    for (size_t row = 0; row < vector_count; ++row)
    {
        features[row * feature_dim + (row % feature_dim)] = 1.0f;
        features[row * feature_dim + ((row * 5 + 3) % feature_dim)] += 0.125f;
    }

    size_t single_loads = 0;
    auto load_feature = [&](size_t row)
    {
        ++single_loads;
        const auto begin = features.begin() + static_cast<std::ptrdiff_t>(row * feature_dim);
        return std::vector<float>(begin, begin + feature_dim);
    };

    std::vector<irt::search::ImageSearchBuildStage> stages;
    std::vector<std::pair<size_t, size_t>>            add_batches;
    size_t                                            build_progress = 0;
    auto progress_callback = [&](const irt::search::ImageSearchBuildProgress &progress)
    {
        stages.push_back(progress.stage);
        if (progress.stage == irt::search::ImageSearchBuildStage::BuildingIndex)
        {
            build_progress = std::max(build_progress, progress.processed_count);
            if (progress.batch_count > 0)
            {
                add_batches.emplace_back(progress.batch_begin, progress.batch_count);
            }
        }
    };

    auto index = irt::search::priv::buildRamIvfPqIndex(vector_count, feature_dim, 5, load_feature, progress_callback);

    ASSERT_TRUE(index);
    EXPECT_NE(std::find(stages.begin(), stages.end(), irt::search::ImageSearchBuildStage::BuildingIndex),
              stages.end());
    const std::vector<std::pair<size_t, size_t>> expected_add_batches{
        { 0, 5},
        { 5, 5},
        {10, 5},
        {15, 2}
    };
    EXPECT_EQ(add_batches, expected_add_batches);
    EXPECT_EQ(build_progress, vector_count);
    EXPECT_EQ(single_loads, vector_count * 2);
}

TEST(ImageSearchTest, FeatureSamplingUsesContiguousBatchCallback)
{
    constexpr int    feature_dim     = 2;
    constexpr size_t vector_count    = 10;
    constexpr size_t training_count  = 10;
    constexpr size_t stride          = 1;
    constexpr size_t training_batch  = 4;
    size_t           single_loads    = 0;
    size_t           indexed_loads   = 0;

    auto load_feature = [&](size_t row)
    {
        ++single_loads;
        return std::vector<float>{static_cast<float>(row), static_cast<float>(row + 1)};
    };

    std::vector<std::pair<size_t, size_t>> loaded_batches;
    auto load_feature_batch = [&](size_t begin, size_t count)
    {
        loaded_batches.emplace_back(begin, count);
        std::vector<float> features;
        features.reserve(count * feature_dim);
        for (size_t row = begin; row < begin + count; ++row)
        {
            features.push_back(static_cast<float>(row));
            features.push_back(static_cast<float>(row + 1));
        }
        return features;
    };

    auto load_feature_index_batch = [&](const std::vector<size_t> &indices)
    {
        ++indexed_loads;
        std::vector<float> features;
        features.reserve(indices.size() * feature_dim);
        for (const auto row : indices)
        {
            features.push_back(static_cast<float>(row));
            features.push_back(static_cast<float>(row + 1));
        }
        return features;
    };


    const auto sample = irt::search::priv::loadTrainingFeatures(
        vector_count, feature_dim, training_count, stride, training_batch, load_feature, load_feature_batch,
        load_feature_index_batch);

    const std::vector<std::pair<size_t, size_t>> expected_batches{
        {0, 4},
        {4, 4},
        {8, 2}
    };
    EXPECT_EQ(loaded_batches, expected_batches);
    EXPECT_EQ(single_loads, 0U);
    EXPECT_EQ(indexed_loads, 0U);
    EXPECT_EQ(sample.count, training_count);
    EXPECT_EQ(sample.indices, (std::vector<size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
}

TEST(ImageSearchTest, FeatureSamplingUsesIndexedBatchCallbackForStridedSamples)
{
    constexpr int    feature_dim     = 2;
    constexpr size_t vector_count    = 10;
    constexpr size_t training_count  = 5;
    constexpr size_t stride          = 2;
    constexpr size_t training_batch  = 3;
    size_t           single_loads    = 0;
    size_t           contiguous_loads = 0;

    auto load_feature = [&](size_t row)
    {
        ++single_loads;
        return std::vector<float>{static_cast<float>(row), static_cast<float>(row + 1)};
    };

    auto load_feature_batch = [&](size_t begin, size_t count)
    {
        ++contiguous_loads;
        std::vector<float> features;
        features.reserve(count * feature_dim);
        for (size_t row = begin; row < begin + count; ++row)
        {
            features.push_back(static_cast<float>(row));
            features.push_back(static_cast<float>(row + 1));
        }
        return features;
    };

    std::vector<std::vector<size_t>> loaded_index_batches;
    auto load_feature_index_batch = [&](const std::vector<size_t> &indices)
    {
        loaded_index_batches.push_back(indices);
        std::vector<float> features;
        features.reserve(indices.size() * feature_dim);
        for (const auto row : indices)
        {
            features.push_back(static_cast<float>(row));
            features.push_back(static_cast<float>(row + 1));
        }
        return features;
    };


    const auto sample = irt::search::priv::loadTrainingFeatures(
        vector_count, feature_dim, training_count, stride, training_batch, load_feature, load_feature_batch,
        load_feature_index_batch);

    const std::vector<std::vector<size_t>> expected_index_batches{
        {0, 2, 4},
        {6, 8}
    };
    EXPECT_EQ(loaded_index_batches, expected_index_batches);
    EXPECT_EQ(single_loads, 0U);
    EXPECT_EQ(contiguous_loads, 0U);
    EXPECT_EQ(sample.count, training_count);
    EXPECT_EQ(sample.indices, (std::vector<size_t>{0, 2, 4, 6, 8}));
}

/**
 * @brief GPU-compatible RAM IVF-PQ indexes use fixed 8-bit PQ codes.
 */
TEST(ImageSearchTest, RamIvfPqGpuCompatibleIndexUsesEightBitCodes)
{
    constexpr int    feature_dim  = 16;
    constexpr size_t vector_count = 16;

    std::vector<float> features(vector_count * feature_dim, 0.0f);
    for (size_t row = 0; row < vector_count; ++row)
    {
        features[row * feature_dim + (row % feature_dim)] = 1.0f;
        features[row * feature_dim + ((row * 3 + 1) % feature_dim)] += 0.25f;
    }

    auto load_feature = [&](size_t row)
    {
        const auto begin = features.begin() + static_cast<std::ptrdiff_t>(row * feature_dim);
        return std::vector<float>(begin, begin + feature_dim);
    };

    auto index = irt::search::priv::buildRamIvfPqIndex(vector_count, feature_dim, 16, load_feature, {}, true);
    ASSERT_TRUE(index);
    EXPECT_EQ(index->ntotal, static_cast<faiss::idx_t>(vector_count));

    auto *ivfpq = dynamic_cast<faiss::IndexIVFPQ *>(index.get());
    ASSERT_NE(ivfpq, nullptr);
    EXPECT_EQ(ivfpq->pq.nbits, 8U);
}

/**
 * @brief CPU disk 模式应使用 IVF + mmap/OnDiskInvertedLists，而不是搜索时整索引读入内存。
 */
TEST(ImageSearchTest, CpuDiskIndexUsesOnDiskIvfInvertedLists)
{
    constexpr int    feature_dim  = 4;
    constexpr size_t vector_count = 16;

    std::vector<float> features(vector_count * feature_dim, 0.0f);
    for (size_t row = 0; row < vector_count; ++row)
    {
        features[row * feature_dim + (row % feature_dim)]       = 1.0f;
        features[row * feature_dim + ((row + 1) % feature_dim)] = 0.01f * static_cast<float>(row + 1);
    }

    auto load_feature = [&](size_t row)
    {
        const auto begin = features.begin() + static_cast<std::ptrdiff_t>(row * feature_dim);
        return std::vector<float>(begin, begin + feature_dim);
    };

    TempDir                                temp;
    const auto                             index_path = temp.path() / "synthetic_disk.faiss";
    std::vector<std::pair<size_t, size_t>> batches;
    auto                                   index = irt::search::priv::buildCpuOnDiskIvfFlatIndex(
        vector_count, feature_dim, index_path, 3, load_feature,
        [&](const irt::search::ImageSearchBuildProgress &progress)
        {
            if (progress.stage == irt::search::ImageSearchBuildStage::BuildingIndex
                && progress.batch_count > 0 && progress.processed_count > vector_count)
            {
                batches.emplace_back(progress.batch_begin, progress.batch_count);
            }
        });
    const auto data_path = irt::search::priv::cpuOnDiskIvfDataPath(index_path);

    ASSERT_TRUE(index);
    EXPECT_TRUE(fs::exists(index_path));
    EXPECT_TRUE(fs::exists(data_path));
    EXPECT_GT(fs::file_size(data_path), 0);
    EXPECT_EQ(index->ntotal, static_cast<faiss::idx_t>(vector_count));

    auto *ivf_index = dynamic_cast<faiss::IndexIVF *>(index.get());
    ASSERT_NE(ivf_index, nullptr);
    ASSERT_NE(ivf_index->invlists, nullptr);
    EXPECT_EQ(index->metric_type, faiss::METRIC_INNER_PRODUCT);
    EXPECT_GE(ivf_index->nprobe, 1U);
    const std::vector<std::pair<size_t, size_t>> expected_batches{
        { 0, 3},
        { 3, 3},
        { 6, 3},
        { 9, 3},
        {12, 3},
        {15, 1}
    };
    EXPECT_EQ(batches, expected_batches);

    const std::string invlists_type = typeid(*ivf_index->invlists).name();
    EXPECT_NE(invlists_type.find("OnDisk"), std::string::npos) << invlists_type;

    auto                      query = load_feature(0);
    std::vector<float>        distances(3);
    std::vector<faiss::idx_t> labels(3);
    index->search(1, query.data(), static_cast<faiss::idx_t>(labels.size()), distances.data(), labels.data());
    EXPECT_GE(labels[0], 0);

    index.reset();
    const auto moved = temp.path() / "relocated" / index_path.filename();
    fs::create_directories(moved.parent_path());
    fs::rename(index_path, moved);
    fs::rename(data_path, irt::search::priv::cpuOnDiskIvfDataPath(moved));
    auto                      reloaded = irt::search::priv::loadCpuOnDiskIvfFlatIndex(moved);
    std::vector<faiss::idx_t> moved_labels(labels.size());
    reloaded->search(1, query.data(), static_cast<faiss::idx_t>(labels.size()), distances.data(), moved_labels.data());
    EXPECT_EQ(moved_labels, labels);
    EXPECT_EQ(reloaded->ntotal, static_cast<faiss::idx_t>(vector_count));
    auto *reloaded_ivf = dynamic_cast<faiss::IndexIVF *>(reloaded.get());
    ASSERT_NE(reloaded_ivf, nullptr);
    ASSERT_NE(reloaded_ivf->invlists, nullptr);
    const std::string reloaded_invlists_type = typeid(*reloaded_ivf->invlists).name();
    EXPECT_NE(reloaded_invlists_type.find("OnDisk"), std::string::npos) << reloaded_invlists_type;
}

/**
 * @brief 高维 DINO 特征下，IVF 训练/Faiss 建库批大小应受内存上限约束。
 *
 * 验证 ``chooseCpuOnDiskIvf*`` 在约 1369×384 维、12500 条向量规模下不会超出
 * ``kCpuOnDiskIvfMaxTrainingBytes`` 与 ``kFaissIndexBuildMaxBatchBytes``。
 */
TEST(ImageSearchTest, CpuDiskIndexBoundsWideFeatureBuffers)
{
    constexpr size_t vector_count = 12500;
    constexpr int    feature_dim  = 1369 * 384;

    const auto nlist          = irt::search::priv::chooseCpuOnDiskIvfListCount(vector_count, feature_dim);
    const auto training_count = irt::search::priv::chooseCpuOnDiskIvfTrainingCount(vector_count, feature_dim, nlist);
    const auto batch_size     = irt::search::priv::chooseFaissIndexBuildBatchSize(256, vector_count, feature_dim);

    const auto bytes_per_feature = static_cast<size_t>(feature_dim) * sizeof(float);

    EXPECT_GE(nlist, 1U);
    EXPECT_LE(nlist, training_count);
    EXPECT_LT(training_count, irt::search::priv::kCpuOnDiskIvfMaxTrainingVectors);
    EXPECT_LE(training_count * bytes_per_feature, irt::search::priv::kCpuOnDiskIvfMaxTrainingBytes);
    EXPECT_LT(batch_size, 256U);
    EXPECT_LE(batch_size * bytes_per_feature, irt::search::priv::kFaissIndexBuildMaxBatchBytes);
}

TEST(ImageSearchTest, FeatureBatchSizeOverflowIsRejectedBeforeCallback)
{
    bool callback_called = false;
    const auto load = [&](size_t, size_t)
    {
        callback_called = true;
        return std::vector<float>{};
    };

    EXPECT_THROW(irt::search::priv::loadFeatureBatch(0, std::numeric_limits<size_t>::max(), 2, load),
                 irt::Exception);
    EXPECT_FALSE(callback_called);
}

TEST(ImageSearchTest, CpuDiskLayoutOverflowIsRejected)
{
    const std::vector<uint64_t> list_sizes{std::numeric_limits<uint64_t>::max()};
    EXPECT_THROW(irt::search::priv::makeCpuOnDiskIvfListMeta(list_sizes, sizeof(float)), irt::Exception);
}

/**
 * @brief 384 维 CLS 特征、万级图库应能成功构建 CPU 磁盘 IVF 索引并落盘。
 */
TEST(ImageSearchTest, CpuDiskIndexBuildsDinoClsSizedGallery)
{
    constexpr size_t vector_count = 12500;
    constexpr int    feature_dim  = 384;

    std::vector<float> features(vector_count * feature_dim, 0.0f);
    for (size_t row = 0; row < vector_count; ++row)
    {
        const size_t first                  = row % feature_dim;
        const size_t second                 = (row * 37 + 11) % feature_dim;
        features[row * feature_dim + first] = 1.0f;
        features[row * feature_dim + second] += 0.25f;
    }

    auto load_feature = [&](size_t row)
    {
        const auto begin = features.begin() + static_cast<std::ptrdiff_t>(row * feature_dim);
        return std::vector<float>(begin, begin + feature_dim);
    };

    TempDir    temp;
    const auto index_path = temp.path() / "dino_cls_sized_disk.faiss";
    auto       index
        = irt::search::priv::buildCpuOnDiskIvfFlatIndex(vector_count, feature_dim, index_path, 256, load_feature);

    ASSERT_TRUE(index);
    EXPECT_EQ(index->ntotal, static_cast<faiss::idx_t>(vector_count));
    EXPECT_TRUE(fs::exists(index_path));
    EXPECT_TRUE(fs::exists(irt::search::priv::cpuOnDiskIvfDataPath(index_path)));
}

/**
 * @brief collectGalleryImages 应递归收集图片文件，忽略非图片，并返回排序后的绝对路径。
 */
TEST(ImageSearchTest, CollectGalleryImagesReturnsSortedAbsoluteImages)
{
    TempDir temp;
    writeFile(temp.path() / "b.png");
    writeFile(temp.path() / "nested" / "c.webp");
    writeFile(temp.path() / "a.JPG");
    writeFile(temp.path() / "notes.txt");

    auto images = irt::search::ImageSearch::collectGalleryImages(temp.path());

    std::vector<fs::path> expected{
        fs::absolute(temp.path() / "a.JPG"),
        fs::absolute(temp.path() / "b.png"),
        fs::absolute(temp.path() / "nested" / "c.webp"),
    };
    std::sort(expected.begin(), expected.end());

    EXPECT_EQ(images, expected);
}

/**
 * @brief collectGalleryImages 应拒绝不存在的图库目录。
 */
TEST(ImageSearchTest, CollectGalleryImagesRejectsMissingDirectory)
{
    TempDir temp;
    expectIrtExceptionCode([&] { irt::search::ImageSearch::collectGalleryImages(temp.path() / "missing"); },
                           irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief collectGalleryImages 应拒绝没有任何图片文件的图库目录。
 */
TEST(ImageSearchTest, CollectGalleryImagesRejectsEmptyGallery)
{
    TempDir temp;
    writeFile(temp.path() / "notes.txt");

    expectIrtExceptionCode([&] { irt::search::ImageSearch::collectGalleryImages(temp.path()); },
                           irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief 加载已有索引时必须显式指定 Faiss 索引路径。
 */
TEST(ImageSearchTest, LoadRequiresExplicitIndexFile)
{
    TempDir temp;

    irt::search::ImageSearch  search;

    expectIrtExceptionCode([&] { search.load("weights.wts", {}); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief 显式图片路径列表构建时，空列表应在加载权重前被拒绝。
 */
TEST(ImageSearchTest, BuildFromExplicitImagePathsRejectsEmptyList)
{
    TempDir temp;

    irt::search::ImageSearch  search;
    const std::vector<irt::search::ImageSearchItem> images;

    expectIrtExceptionCode([&] { search.build("weights.wts", images, temp.path() / "index.faiss"); },
                           irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief 未注册的模型名应在 ImageSearch 构造时被拒绝。
 */
TEST(ImageSearchTest, ConstructorRejectsUnsupportedModel)
{
    irt::search::ImageSearchConfig config;
    config.model_name   = "not_a_model";
    config.feature_name = "layer4";

    expectIrtExceptionCode([&] { irt::search::ImageSearch search(config); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief 空特征名应在构造 ImageSearch 时被拒绝。
 */
TEST(ImageSearchTest, ConstructorRejectsEmptyFeatureName)
{
    irt::search::ImageSearchConfig config;
    config.model_name   = "resnet18";
    config.feature_name = "";

    expectIrtExceptionCode([&] { irt::search::ImageSearch search(config); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

/**
 * @brief 未 buildOrLoad 的检索器调用 search 时应返回未就绪错误。
 */
TEST(ImageSearchTest, SearchBeforeBuildOrLoadThrowsInvalidOperation)
{
    irt::search::ImageSearchConfig config;
    config.model_name   = "resnet18";
    config.feature_name = "layer4";
    irt::search::ImageSearch search(config);

    expectIrtExceptionCode([&] { search.search("query.jpg"); }, irt::Status::INVALID_OPERATION);

    config.index_storage = irt::search::IndexStorage::Disk;
    irt::search::ImageSearch disk_search(config);

    expectIrtExceptionCode([&] { disk_search.search("query.jpg"); }, irt::Status::INVALID_OPERATION);
}

/**
 * @brief 移动构造后的检索器应保留配置字段，便于作为可移动资源返回。
 */
TEST(ImageSearchTest, MoveConstructedSearcherKeepsConfiguration)
{
    irt::search::ImageSearchConfig config;
    config.model_name   = "resnet18";
    config.feature_name = "layer4";
    irt::search::ImageSearch source(config);
    irt::search::ImageSearch moved(std::move(source));

    EXPECT_EQ(moved.config().model_name, "resnet18");
    EXPECT_EQ(moved.config().feature_name, "layer4");
    EXPECT_FALSE(moved.isReady());
}

TEST(ImageSearchContractTest, FingerprintTracksNumericSemanticsIndependentlyOfPlacement)
{
    irt::PreprocessSpec spec;
    auto                other = spec;
    other.backend             = irt::PreprocessBackend::CUDA;
    other.max_source_width    = 3840;
    other.max_source_height   = 2160;
    EXPECT_EQ(irt::preprocessSemanticFingerprint(spec), irt::preprocessSemanticFingerprint(other));
    other.mean[1] = std::nextafter(other.mean[1], 1.f);
    EXPECT_NE(irt::preprocessSemanticFingerprint(spec), irt::preprocessSemanticFingerprint(other));
}

TEST(ImageSearchTest, StrictLoadReportsMissingWeightsAsInvalidArgument)
{
    TempDir    temp;
    const auto index = temp.path() / "test.faiss";
    writeFile(index);
    std::ofstream(temp.path() / "test.manifest.json") << R"({"kind":"image_search"})";
    irt::search::ImageSearch search;
    expectIrtExceptionCode([&] { search.load(temp.path() / "absent.wts", index); },
                           irt::Status::ERROR_INVALID_ARGUMENT);
}

static fs::path currentImageIndex(const fs::path &root)
{
    std::string name;
    std::getline(std::ifstream(root / "CURRENT", std::ios::binary), name);
    return root / name / "index.faiss";
}

TEST(ImageSearchTest, PublicationKeepsPinnedGenerationsAndNeverResolvesAnInvalidPointer)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    TempDir           temp;
    const auto        assets = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const auto        root   = temp.path() / "parts.faiss";
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    config.index_storage = IndexStorage::Disk;
    const std::vector<ImageSearchItem> first{
        {17, assets / "bus.jpg"},
        {89, assets / "dog.jpg"}
    };
    const std::vector<ImageSearchItem> second{
        {100, assets / "dog.jpg"},
        {200, assets / "bus.jpg"}
    };
    ImageSearch writer(config);
    writer.build(weights, first, root);
    ASSERT_TRUE(fs::is_regular_file(root / "CURRENT"));
    const auto old   = currentImageIndex(root);
    auto       query = writer.encode(first.front().image_path);
    {
        ImageSearch pinned(config);
        pinned.load(weights, root);
        writer.build(weights, second, root);
        EXPECT_NE(currentImageIndex(root), old);
        EXPECT_TRUE(fs::exists(old));
        EXPECT_EQ(pinned.search(query, 1).at(0).image_id, 17);
        EXPECT_EQ(writer.search(query, 1).at(0).image_id, 200);
        EXPECT_EQ(writer.indexPath(), root);
    }
    writer.build(weights, first, root);
    EXPECT_FALSE(fs::exists(old));
    auto path = currentImageIndex(root);
    ASSERT_TRUE(fs::is_regular_file(path));
    std::ofstream(root / "CURRENT") << "../other";
    EXPECT_THROW(writer.load(weights, root), irt::Exception);
    EXPECT_THROW(writer.buildOrLoad(weights, first, root), irt::Exception);
    EXPECT_EQ(writer.search(query, 1).at(0).image_id, 17);
    EXPECT_TRUE(fs::exists(path));
}

TEST(ImageSearchTest, GpuFlatReopensCpuGalleryWithIdenticalTopHit)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    TempDir temp;
    const auto images = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const auto path = temp.path() / "flat.faiss";
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    ImageSearch cpu(config);
    cpu.build(weights, std::vector<ImageSearchItem>{{17, images / "bus.jpg"}, {89, images / "dog.jpg"}}, path);
    const auto query = cpu.encode(images / "dog.jpg");
    const auto expected = cpu.search(query, 1).at(0);
    ASSERT_EQ(expected.image_id, 89);
    config.faiss_backend = FaissBackend::GPU;
    ImageSearch gpu(config);
    gpu.load(weights, path);
    const auto actual = gpu.search(query, 1).at(0);
    EXPECT_EQ(actual.image_id, expected.image_id);
    EXPECT_NEAR(actual.score, expected.score, 1e-3f);
}

TEST(ImageSearchTest, RejectsAmbiguousRowsAndDamagedPayloadBeforeReplacingGallery)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    TempDir           temp;
    const auto        assets = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const auto        index  = temp.path() / "parts.faiss";
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    ImageSearch                        gallery(config);
    const std::vector<ImageSearchItem> items{
        {17, assets / "bus.jpg"},
        {89, assets / "dog.jpg"}
    };
    gallery.build(weights, items, index);
    const auto payload   = currentImageIndex(index);
    const auto sidecar   = irt::util::manifestPathForDataFile(payload);
    bool       truncated = false;
    EXPECT_THROW(
        gallery.build(weights, items, index,
                      [&](const auto &event)
                      {
                          if (event.stage == ImageSearchBuildStage::BuildingIndex && event.batch_count == 0
                              && event.processed_count == event.total_count)
                          {
                              for (const auto &entry : fs::directory_iterator(index))
                              {
                                  auto candidate = entry.path() / "index.faiss";
                                  if (entry.is_directory() && candidate != payload && fs::is_regular_file(candidate))
                                  {
                                      fs::resize_file(candidate, 6);
                                      truncated = true;
                                  }
                              }
                          }
                      }),
        irt::Exception);
    ASSERT_TRUE(truncated);
    ASSERT_EQ(currentImageIndex(index), payload);
    const auto manifest = irt::util::loadJsonManifest(sidecar);
    auto       write    = [&](const auto &fields)
    {
        irt::util::writeJsonManifest(sidecar, {fields.begin(), fields.end()});
    };
    for (const auto &[key, value] : irt::util::ManifestEntries{
             {"image_count",  "2?"},
             { "image.1.id", "89x"},
             { "image.1.id",  "90"},
             { "image.0.fnv1a64", "123"},
             { "image_rows_fnv1a64", ""},
             { "image.1.id",  "17"},
             {"feature_dim",   "1"}
    })
    {
        SCOPED_TRACE(key);
        auto changed = manifest;
        changed[key] = value;
        write(changed);
        EXPECT_THROW(gallery.load(weights, index), irt::Exception);
        EXPECT_EQ(gallery.galleryIds(), (std::vector<int64_t>{17, 89}));
    }
    write(manifest);
    {
        std::fstream f(payload, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(-1, std::ios::end);
        const int byte = f.get();
        f.seekp(-1, std::ios::end);
        f.put(char(byte ^ 1));
    }
    EXPECT_THROW(gallery.buildOrLoad(weights, items, index), irt::Exception);
    auto duplicate        = items;
    duplicate[1].image_id = 17;
    EXPECT_THROW(gallery.build(weights, duplicate, index), irt::Exception);
    EXPECT_EQ(gallery.galleryIds(), (std::vector<int64_t>{17, 89}));
}

TEST(ImageSearchTest, StaleWriterCannotReplaceAnotherCommitOrRemoveTheRecoveryCopy)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    TempDir           temp;
    const auto        image = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics/bus.jpg";
    const auto        root  = temp.path() / "parts.faiss";
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    ImageSearch writer(config);
    auto        row = [&](int id)
    {
        return std::vector<ImageSearchItem>{
            {id, image}
        };
    };
    writer.build(weights, row(1), root);
    const auto original  = currentImageIndex(root);
    bool       committed = false;
    EXPECT_THROW(writer.build(weights, row(2), root,
                              [&](const auto &event)
                              {
                                  if (!committed && event.stage == ImageSearchBuildStage::BuildingIndex)
                                  {
                                      ImageSearch other(config);
                                      other.build(weights, row(3), root);
                                      committed = true;
                                  }
                              }),
                 irt::Exception);
    ASSERT_TRUE(committed);
    ASSERT_EQ(writer.galleryIds(), std::vector<int64_t>{1});
    writer.load(weights, root);
    ASSERT_EQ(writer.galleryIds(), std::vector<int64_t>{3});
    EXPECT_THROW(writer.build(weights, row(4), root, [](const auto &) { throw std::runtime_error("cancel"); }),
                 std::runtime_error);
    EXPECT_TRUE(fs::exists(original));
    const auto portable = temp.path() / "portable.faiss";
    fs::copy(root, portable, fs::copy_options::recursive);
    writer.load(weights, portable);
    EXPECT_EQ(writer.galleryIds(), std::vector<int64_t>{3});

    // A lost pointer must not turn a published directory into a fresh build target.
    ASSERT_TRUE(fs::remove(portable / "CURRENT"));
    EXPECT_THROW(writer.buildOrLoad(weights, row(4), portable), irt::Exception);
    EXPECT_FALSE(fs::exists(portable / "CURRENT"));
    EXPECT_TRUE(fs::exists(portable / original.parent_path().filename() / "index.faiss"));
    EXPECT_EQ(writer.galleryIds(), std::vector<int64_t>{3});

    // The previous flat layout remains readable. Never replace a file with a directory in place.
    auto flat    = temp.path() / "legacy.faiss";
    auto payload = currentImageIndex(root);
    fs::copy_file(payload, flat);
    fs::copy_file(irt::util::manifestPathForDataFile(payload), irt::util::manifestPathForDataFile(flat));
    writer.load(weights, flat);
    EXPECT_EQ(writer.galleryIds(), std::vector<int64_t>{3});
    EXPECT_THROW(writer.build(weights, row(4), flat), irt::Exception);
    EXPECT_TRUE(fs::is_regular_file(flat));
    EXPECT_EQ(writer.galleryIds(), std::vector<int64_t>{3});
}

TEST(ImageSearchTest, QueriesAreIndependentAcrossCompatibleGalleriesAndFailedReloads)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    TempDir           temp;
    const auto        assets = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const auto        index  = temp.path() / "one.faiss";
    const auto        other  = temp.path() / "two.faiss";
    const auto        bus = assets / "bus.jpg", dog = assets / "dog.jpg";
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    ImageSearch gallery(config);
    gallery.build(weights,
                  std::vector<ImageSearchItem>{
                      {17, bus},
                      {89, dog}
    },
                  index);
    auto image = cv::imread(bus.string());
    ASSERT_FALSE(image.empty());
    auto a = gallery.encode(image);
    auto b = gallery.encode(dog);
    EXPECT_EQ(gallery.search(image, 1).at(0).image_id, 17);
    image.setTo(cv::Scalar::all(0));
    EXPECT_EQ(gallery.search(a, 1).at(0).image_id, 17);
    EXPECT_EQ(gallery.search(b, 1).at(0).image_id, 89);
    EXPECT_EQ(gallery.search(a, 2).at(1).image_id, 89);
    EXPECT_THROW(gallery.search(a, 0), irt::Exception);

    ImageSearch                        second(config);
    const std::vector<ImageSearchItem> swapped{
        {900, dog},
        {100, bus}
    };
    second.build(weights, swapped, other);
    EXPECT_EQ(second.search(a, 1).at(0).image_id, 100);
    EXPECT_THROW(gallery.buildOrLoad(weights, swapped, other, false,
                                     [&](const auto &event)
                                     {
                                         EXPECT_EQ(gallery.search(b, 1).at(0).image_id, 89);
                                         if (event.processed_count == event.total_count)
                                             throw std::runtime_error("abort at completion");
                                     }),
                 std::runtime_error);
    EXPECT_EQ(gallery.search(a, 1).at(0).image_id, 17);
    EXPECT_EQ(gallery.indexPath(), index);
    auto reader = std::async(std::launch::async,
                             [&]
                             {
                                 for (int i = 0; i < 100; ++i)
                                 {
                                     auto hits = gallery.search(a, 2);
                                     EXPECT_TRUE((hits.at(0).image_id == 17 && hits.at(1).image_id == 89)
                                                 || (hits.at(0).image_id == 100 && hits.at(1).image_id == 900));
                                 }
                             });
    gallery.load(weights, other);
    reader.get();
    EXPECT_EQ(gallery.search(b, 1).at(0).image_id, 900);
    config.norm = irt::features::FeatureNorm::L1;
    ImageSearch incompatible(config);
    incompatible.build(weights, swapped, temp.path() / "different.faiss");
    EXPECT_THROW(incompatible.search(a, 1), irt::Exception);
}

TEST(ImageSearchTest, AbortedRebuildPreservesPublishedRowsAndExistingDiskReaders)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    const auto assets = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const auto bus = assets / "bus.jpg", dog = assets / "dog.jpg";
    for (auto storage : {IndexStorage::RAM, IndexStorage::Disk})
    {
        TempDir           temp;
        const auto        index = temp.path() / "parts.faiss";
        ImageSearchConfig config;
        config.faiss_backend = FaissBackend::CPU;
        config.index_storage = storage;
        ImageSearch gallery(config);
        gallery.build(weights,
                      std::vector<ImageSearchItem>{
                          {17, bus},
                          {89, dog}
        },
                      index);
        const auto                         query = gallery.encode(bus);
        const std::vector<ImageSearchItem> swapped{
            {900, dog},
            {100, bus}
        };
        ImageSearch reader(config);
        reader.load(weights, index);
        bool reached = false;
        EXPECT_THROW(gallery.build(weights, swapped, index,
                                   [&](const auto &event)
                                   {
                                       if (event.stage == ImageSearchBuildStage::BuildingIndex && !event.batch_count
                                           && event.processed_count == event.total_count)
                                       {
                                           reached = true;
                                           throw std::runtime_error("stop before publication");
                                       }
                                   }),
                     std::runtime_error);
        ASSERT_TRUE(reached);
        ImageSearch reopened(config);
        reopened.load(weights, index);
        EXPECT_EQ(reopened.search(query, 1).at(0).image_id, 17);
        gallery.build(weights, swapped, index);
        reopened.load(weights, index);
        EXPECT_EQ(reopened.search(query, 1).at(0).image_id, 100);
        EXPECT_EQ(reader.search(query, 1).at(0).image_id, 17);
    }
}

TEST(ImageSearchTest, IdentityFollowsContentAcrossMovesAndRestoredTimestamps)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    using namespace irt::search;
    TempDir    temp;
    const auto assets = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const auto index  = temp.path() / "parts.faiss";
    const auto photo  = temp.path() / "a.jpg";
    const auto moved  = temp.path() / "b.jpg";
    const auto length = std::max(fs::file_size(assets / "bus.jpg"), fs::file_size(assets / "dog.jpg"));
    fs::copy_file(assets / "bus.jpg", photo);
    fs::resize_file(photo, length);
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    ImageSearch gallery(config);
    gallery.build(weights,
                  std::vector<ImageSearchItem>{
                      {17, photo}
    },
                  index);
    fs::rename(photo, moved);
    fs::last_write_time(moved, fs::last_write_time(moved) - std::chrono::hours(1));
    const auto                         stamp = fs::last_write_time(moved);
    const std::vector<ImageSearchItem> items{
        {17, moved}
    };
    std::vector<ImageSearchBuildStage> stages;
    auto                               record = [&](const auto &event)
    {
        stages.push_back(event.stage);
    };
    gallery.buildOrLoad(weights, items, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), ImageSearchBuildStage::LoadingIndex);
    fs::copy_file(assets / "dog.jpg", moved, fs::copy_options::overwrite_existing);
    fs::resize_file(moved, length);
    fs::last_write_time(moved, stamp);
    stages.clear();
    gallery.buildOrLoad(weights, items, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), ImageSearchBuildStage::LoadingModel);
    const auto copy = temp.path() / fs::path(weights).filename();
    fs::copy_file(weights, copy);
    fs::last_write_time(copy, fs::last_write_time(weights));
    auto mutate = [&]
    {
        std::fstream f(copy, std::ios::in | std::ios::out | std::ios::binary);
        const auto   ch = f.get();
        f.seekp(0);
        f.put(char(ch ^ 1));
        f.close();
        fs::last_write_time(copy, fs::last_write_time(weights));
    };
    gallery.load(copy, index);
    mutate();
    EXPECT_THROW(gallery.load(copy, index), irt::Exception);
    expectIrtExceptionCode([&] { gallery.search(moved, 1); }, irt::Status::ERROR_INVALID_ARGUMENT);
    mutate();
    EXPECT_EQ(gallery.search(moved, 1).at(0).image_id, 17);
}

TEST(ImageSearchTest, ReusesOnlyMatchingGalleryAndFeatureSemantics)
{
    const char *weights = std::getenv("INFERRT_TEST_RESNET18_WEIGHTS");
    if (!weights)
        GTEST_SKIP() << "Set INFERRT_TEST_RESNET18_WEIGHTS for a real ResNet18";
    TempDir    temp;
    const auto gallery = temp.path() / "gallery";
    fs::create_directory(gallery);
    const auto assets = fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    fs::copy_file(assets / "bus.jpg", gallery / "bus.jpg");
    const auto index = temp.path() / "test.faiss";
    using namespace irt::search;
    ImageSearchConfig config;
    config.faiss_backend = FaissBackend::CPU;
    ImageSearch search(config);
    using Stage = ImageSearchBuildStage;
    std::vector<Stage> stages;
    auto               record = [&](const auto &event)
    {
        stages.push_back(event.stage);
    };
    search.buildOrLoad(weights, gallery, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), Stage::LoadingModel);
    fs::copy_file(assets / "dog.jpg", gallery / "dog.jpg");
    stages.clear();
    search.buildOrLoad(weights, gallery, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), Stage::LoadingModel);
    EXPECT_EQ(search.galleryIds(), (std::vector<int64_t>{0, 1}));
    config.preprocess_backend = irt::PreprocessBackend::CUDA;
    config.model_batch_size   = 2;
    ImageSearch moved(config);
    stages.clear();
    moved.buildOrLoad(weights, gallery, index, false, record);
    EXPECT_EQ(stages, (std::vector<Stage>{Stage::LoadingIndex, Stage::LoadingIndex}));
    const std::vector<ImageSearchItem> items{
        {43, gallery / "bus.jpg"},
        {72, gallery / "dog.jpg"}
    };
    stages.clear();
    moved.buildOrLoad(weights, items, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), Stage::LoadingModel);
    EXPECT_EQ(moved.galleryIds(), (std::vector<int64_t>{43, 72}));
    config.norm = irt::features::FeatureNorm::L1;
    ImageSearch changed(config);
    expectIrtExceptionCode([&] { changed.load(weights, index); }, irt::Status::ERROR_INVALID_ARGUMENT);
    stages.clear();
    changed.buildOrLoad(weights, items, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), Stage::LoadingModel);
    ASSERT_TRUE(fs::remove(irt::util::manifestPathForDataFile(currentImageIndex(index))));
    stages.clear();
    changed.buildOrLoad(weights, items, index, false, record);
    ASSERT_FALSE(stages.empty());
    EXPECT_EQ(stages.front(), Stage::LoadingModel);
    // A matching manifest must never turn a corrupt FAISS payload into an implicit rebuild.
    const auto payload = currentImageIndex(index);
    std::ofstream(payload, std::ios::binary | std::ios::trunc) << "broken";
    expectIrtExceptionCode([&] { changed.buildOrLoad(weights, items, index); }, irt::Status::ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(fs::file_size(payload), 6u);
    std::ofstream(irt::util::manifestPathForDataFile(payload)) << "[]";
    expectIrtExceptionCode([&] { changed.buildOrLoad(weights, items, index); }, irt::Status::ERROR_INVALID_ARGUMENT);
}
