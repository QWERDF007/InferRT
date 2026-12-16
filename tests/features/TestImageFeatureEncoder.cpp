#include "../packaging/component_consumer/RgbGraph.hpp"
#include <gtest/gtest.h>
#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <inferrt/model/BackendRuntime.hpp>
#include <inferrt/util/FileManifest.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>

namespace {
struct ScopedEnvironment
{
    const char *key;
    std::string previous;

    ScopedEnvironment(const char *name, const std::string &value) : key(name)
    {
        if (const auto old = std::getenv(key))
            previous = old;
        set(value);
    }

    void set(const std::string &value) const
    {
#ifdef _WIN32
        EXPECT_EQ(_putenv_s(key, value.c_str()), 0);
#else
        EXPECT_EQ(value.empty() ? unsetenv(key) : setenv(key, value.c_str(), 1), 0);
#endif
    }

    ~ScopedEnvironment() { set(previous); }
};
} // namespace

TEST(ImageFeatureEncoderTest, SelectsExportedGraphOutputAndUsesGraphGeometry)
{
    using namespace irt::features;
    namespace fs = std::filesystem;
    const auto dir = fs::path(testing::TempDir()) / ("rgb-graph-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(dir));
    const auto cache = dir / "cache";
    const ScopedEnvironment location("INFERRT_CACHE_DIR", cache.string());
    const ScopedEnvironment budget("INFERRT_FEATURE_CACHE_BYTES", "100000000");
    const auto graph = dir / "rgb.onnx";
    writeRgbGraph(graph);
    const auto legacy = dir / "rgb.engine";
    const auto manifest = dir / "rgb.manifest.json";
    std::ofstream(legacy) << "legacy";
    std::ofstream(manifest) << "{}";
    auto engines = [&] {
        std::map<fs::path, fs::file_time_type> result;
        for (const auto &file : fs::recursive_directory_iterator(dir))
            if (file.path().extension() == ".engine" && file.path() != legacy)
                result.emplace(file.path(), file.last_write_time());
        return result;
    };
    const cv::Mat red(44, 48, CV_8UC3, cv::Scalar(0, 0, 255)), blue(44, 48, CV_8UC3, cv::Scalar(255, 0, 0));
    auto config = ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    config.model_precision = irt::model::ModelPrecision::FP32;
    config.model_batch_size = 2;
    {
        ImageFeatureEncoder encoder(config, graph);
        const auto rows = encoder.extractBatch(std::vector<cv::Mat>{red, blue, red});
        ASSERT_EQ(rows.size(), 9u);
        EXPECT_GT(rows[0], rows[2]);
        EXPECT_LT(rows[3], rows[5]);
        EXPECT_NEAR(rows[0], rows[6], 1e-5f);
        ImageFeatureEncoder reopened(config, graph);
        const auto single = reopened.extract(red);
        ASSERT_EQ(single.size(), 3u);
        EXPECT_NEAR(single[0], rows[0], 1e-5f);
    }
    const auto initial = engines();
    ASSERT_EQ(initial.size(), 1u);
    EXPECT_TRUE(fs::exists(cache));
    EXPECT_FALSE(fs::exists(dir / "rgb.onnx.inferrt-cache"));
    const auto moved = dir / "renamed.onnx";
    fs::rename(graph, moved);
    EXPECT_GT(ImageFeatureEncoder(config, moved).extract(red).at(0), 0.0f);
    EXPECT_EQ(engines(), initial);
    fs::rename(moved, graph);
    RoiFeatureConfig roi;
    roi.model_precision = config.model_precision;
    const RoiFrame frame{blue, {{{4, 4, 36, 36}, {}}}};
    RoiFeatureEncoder roi_encoder(roi, graph);
    const auto roi_summary = roi_encoder.executionSummary();
    EXPECT_FALSE(roi_summary.model_name.empty());
    EXPECT_FALSE(roi_summary.runtime.empty());
    EXPECT_EQ(roi_summary.requested_precision, "FP32");
    EXPECT_EQ(roi_summary.input_width, 32);
    EXPECT_EQ(roi_summary.input_height, 32);
    EXPECT_FALSE(roi_summary.cache_identity.empty());
    const auto trace = roi_encoder.trace(std::span(&frame, 1));
    EXPECT_NE(trace.plan.find("input=32x32"), std::string::npos);
    EXPECT_NE(trace.plan.find("grid=2x2"), std::string::npos);
    ASSERT_EQ(trace.batches.size(), 1u);
    EXPECT_EQ(trace.batches.at(0).at(0).placement, cv::Rect(0, 0, 32, 32));
    const auto &result = trace.frames;
    ASSERT_EQ(result.at(0).features.size(), 3u);
    EXPECT_LT(result[0].features[0], result[0].features[2]);
    const auto warm = engines();
    ASSERT_EQ(warm.size(), 2u);
    EXPECT_GT(ImageFeatureEncoder(config, graph).extract(red).at(0), 0.0f);
    EXPECT_EQ(engines(), warm) << "A/B/A must reuse the first output without rewriting either engine";
    const auto damaged = initial.begin()->first;
    std::ofstream(damaged, std::ios::binary | std::ios::trunc) << "bad";
    ASSERT_EQ(fs::file_size(damaged), 3u);
    EXPECT_GT(ImageFeatureEncoder(config, graph).extract(red).at(0), 0.0f);
    const auto repaired = engines();
    EXPECT_TRUE(std::any_of(repaired.begin(), repaired.end(), [&](const auto &entry) {
        return !warm.contains(entry.first) && fs::file_size(entry.first) > 3u;
    })) << "The repair must publish a fresh generation";
    for (const auto &[path, time] : warm)
        if (path != damaged)
            EXPECT_EQ(repaired.at(path), time);
    EXPECT_GT(ImageFeatureEncoder(config, graph).extract(red).at(0), 0.0f);
    EXPECT_EQ(engines(), repaired);
    config.feature_name = "avg"; // An internal tensor in the graph, never exported.
    try
    {
        (void)ImageFeatureEncoder(config, graph);
        FAIL() << "Accepted a hidden graph tensor";
    }
    catch (const irt::Exception &error)
    {
        EXPECT_EQ(error.code(), irt::Status::ERROR_INVALID_ARGUMENT);
    }
    EXPECT_EQ(fs::file_size(legacy), 6u);
    EXPECT_EQ(fs::file_size(manifest), 2u);
    EXPECT_EQ(engines(), repaired) << "A rejected output must not publish an engine";
    fs::remove_all(dir);
}

TEST(ImageFeatureEncoderTest, LimitsCachedEnginesWithoutRemovingForeignFiles)
{
    using namespace irt::features;
    namespace fs = std::filesystem;
    const auto dir = fs::path(testing::TempDir()) / ("rgb-budget-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(dir));
    const auto graph = dir / "rgb.onnx";
    writeRgbGraph(graph);
    const ScopedEnvironment location("INFERRT_CACHE_DIR", dir.string());
    const ScopedEnvironment budget("INFERRT_FEATURE_CACHE_BYTES", "100000000");
    const cv::Mat red(44, 48, CV_8UC3, cv::Scalar(0, 0, 255));
    auto config = ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    config.model_precision = irt::model::ModelPrecision::FP32;
    auto run = [&] { EXPECT_GT(ImageFeatureEncoder(config, graph).extract(red).at(0), 0.0f); };
    auto files = [&] {
        std::vector<fs::path> paths;
        for (const auto &entry : fs::recursive_directory_iterator(dir))
            if (entry.path().extension() == ".engine")
                paths.push_back(entry.path());
        return paths;
    };
    run();
    ASSERT_EQ(files().size(), 1u);
    const auto first = files().front();
    const auto keep = first.parent_path().parent_path() / "notes.txt";
    std::ofstream(keep) << "mine";
    std::ofstream(graph, std::ios::binary | std::ios::app) << "\x32\x04test";
    run();
    ASSERT_EQ(files().size(), 2u);
    auto both = files();
    const auto second = both.front() == first ? both.back() : both.front();
    budget.set(std::to_string(fs::file_size(second)));
    const auto unknown = first.parent_path() / "notes.txt";
    std::ofstream(unknown) << "keep this generation";
    run();
    EXPECT_TRUE(fs::exists(first));
    ASSERT_TRUE(fs::remove(unknown));
    run();
    EXPECT_FALSE(fs::exists(first));
    EXPECT_TRUE(fs::exists(second));
    EXPECT_EQ(fs::file_size(keep), 4u);
    writeRgbGraph(graph);
    budget.set("1");
    run();
    EXPECT_EQ(files(), std::vector<fs::path>{second});
    budget.set("0");
    run();
    EXPECT_EQ(files(), std::vector<fs::path>{second});
    budget.set("100000000");
    run();
    EXPECT_EQ(files().size(), 2u) << "An evicted key must be reusable";
    fs::remove_all(dir);
}

TEST(ImageFeatureEncoderTest, ResolvesGlobalFeaturesWithoutWeights)
{
    using irt::features::ImageFeatureEncoder;
    EXPECT_EQ(ImageFeatureEncoder::configFor("RESNET18").feature_name, "avgpool");
    EXPECT_EQ(ImageFeatureEncoder::configFor("vit").feature_name, "cls");
    EXPECT_EQ(ImageFeatureEncoder::configFor("vit_small_patch14_reg4_dinov2").feature_name, "x_norm_clstoken");
    EXPECT_EQ(ImageFeatureEncoder::configFor("resnet18", "layer3").feature_name, "layer3");
    EXPECT_THROW(ImageFeatureEncoder::configFor("yolov8n"), irt::Exception);
}

TEST(ImageFeatureEncoderTest, IndexedBatchFollowsRequestedImageOrder)
{
    const char *weights = std::getenv("ROI_DINO_WEIGHTS");
    if (!weights) GTEST_SKIP() << "Set ROI_DINO_WEIGHTS to the DINOv3 S16 weights";
    const auto images = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "assets/pics";
    const std::vector<std::filesystem::path> paths{images / "bus.jpg", images / "dog.jpg"};
    irt::features::FeatureExtractionConfig config;
    config.model_name = "dinov3_vits16";
    config.feature_name = "x_norm_clstoken";
    config.model_batch_size = 2;
    config.model_precision = irt::model::ModelPrecision::FP16;
    irt::features::ImageFeatureEncoder encoder(config, weights);
    const auto ordered = encoder.extractBatch(paths, 0, 2);
    const auto reverse = encoder.extractBatch(paths, std::vector<size_t>{1, 0});
    const auto width = static_cast<size_t>(encoder.featureDim());
    ASSERT_EQ(width, 384U);
    ASSERT_EQ(ordered.size(), width * 2);
    ASSERT_EQ(reverse.size(), ordered.size());
    for (size_t i = 0; i < width; ++i)
    {
        EXPECT_NEAR(reverse[i], ordered[width + i], 0.0003f);
        EXPECT_NEAR(reverse[width + i], ordered[i], 0.0003f);
    }
    EXPECT_FALSE(std::equal(ordered.begin(), ordered.begin() + width, ordered.begin() + width));

    const auto bus = cv::imread(paths[0].string());
    const auto dog = cv::imread(paths[1].string());
    cv::Mat padded(bus.rows, bus.cols + 17, bus.type());
    auto view = padded.colRange(3, 3 + bus.cols);
    bus.copyTo(view);
    ASSERT_FALSE(view.isContinuous());
    const std::vector<cv::Mat> frames{view, dog, view};
    const auto rows = encoder.extractBatch(frames);
    ASSERT_EQ(rows.size(), 3 * width);
    const auto single = encoder.extract(view);
    ASSERT_EQ(single.size(), width);
    for (size_t i = 0; i < width; ++i)
    {
        EXPECT_NEAR(rows[i], ordered[i], 0.0003f);
        EXPECT_NEAR(rows[width + i], ordered[width + i], 0.0003f);
        EXPECT_NEAR(rows[2 * width + i], single[i], 0.0003f);
    }

    // A singleton tail can select a different TensorRT kernel than the full batch.
    // Use the FP16 cross-batch bounds from test_cross_batch_embedding_accuracy.
    const auto first = cv::Mat(ordered, false).rowRange(0, static_cast<int>(width));
    const auto tail = cv::Mat(rows, false).rowRange(static_cast<int>(2 * width), static_cast<int>(3 * width));
    EXPECT_LE(cv::norm(first, tail, cv::NORM_INF), 2e-3);
    EXPECT_GE(first.dot(tail) / (cv::norm(first) * cv::norm(tail)), 0.9999);
    EXPECT_EQ(encoder.featureShape().elementCount(), width);
    EXPECT_EQ(encoder.extractTensorBatch(frames).size(), rows.size());
    EXPECT_TRUE(encoder.extractBatch(std::span<const cv::Mat>{}).empty());
    EXPECT_THROW(encoder.extract(cv::Mat{}), irt::Exception);
    EXPECT_THROW(encoder.extract(cv::Mat(5, 5, CV_32FC3)), irt::Exception);
}

namespace irt::model {
INFERRT_MODEL_API void SetBackendRuntimeFactoryOverride(
    std::unique_ptr<IBackendRuntime> (*factory)(ModelRuntime::Backend)) noexcept;
} // namespace irt::model

TEST(ImageFeatureEncoderTest, RoiEncoderRejectsWeightsReplacementDuringConstruction)
{
    using namespace irt::features;
    namespace fs = std::filesystem;

    struct FactoryOverrideGuard
    {
        explicit FactoryOverrideGuard(
            std::unique_ptr<irt::model::IBackendRuntime> (*factory)(irt::model::ModelRuntime::Backend)) noexcept
        {
            irt::model::SetBackendRuntimeFactoryOverride(factory);
        }
        ~FactoryOverrideGuard() noexcept
        {
            irt::model::SetBackendRuntimeFactoryOverride(nullptr);
        }
    };

    struct MutatingState
    {
        fs::path replacement;
        bool     mutate{false};
    };
    static MutatingState *g_state = nullptr;

    class StubRoiBackend final : public irt::model::IBackendRuntime
    {
    public:
        irt::model::ModelRuntime::Backend backend() const noexcept override
        {
            return irt::model::ModelRuntime::Backend::ONNXRuntime;
        }
        void load(const std::string &path, const irt::model::IModelConfig &, const std::string &) override
        {
            if (g_state && g_state->mutate)
                fs::copy_file(g_state->replacement, path, fs::copy_options::overwrite_existing);
        }
        std::vector<std::string> ioTensorNames(irt::TensorIOMode mode) const override
        {
            return mode == irt::TensorIOMode::Input ? std::vector<std::string>{"image"}
                                                    : std::vector<std::string>{"x_norm_patchtokens"};
        }
        irt::Shape tensorShape(const std::string &name) const override
        {
            return name == "image" ? irt::Shape{1, 3, 32, 32} : irt::Shape{1, 4, 3};
        }
        irt::TensorDataType tensorDataType(const std::string &) const override { return irt::TensorDataType::F32; }
        irt::MemoryKind     ioMemoryKind(irt::TensorIOMode) const noexcept override { return irt::MemoryKind::HOST; }
        void                setTensorShape(const std::string &, const irt::Shape &) override {}

    protected:
        void executeNormalized(std::span<const irt::BufferView>, irt::ExecuteOptions) override {}
    };

    const auto dir = fs::path(testing::TempDir()) / ("roi-digest-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(dir));
    const auto graph_a = dir / "a.onnx";
    const auto graph_b = dir / "b.onnx";
    const auto target  = dir / "target.onnx";
    writeRgbGraph(graph_a);
    writeRgbGraph(graph_b);
    {
        std::ofstream append(graph_b, std::ios::binary | std::ios::app);
        append << "mutated";
    }
    ASSERT_NE(irt::util::fileChecksum(graph_a), irt::util::fileChecksum(graph_b));

    MutatingState state{graph_b, false};
    g_state = &state;
    FactoryOverrideGuard guard(
        +[](irt::model::ModelRuntime::Backend) -> std::unique_ptr<irt::model::IBackendRuntime>
        { return std::make_unique<StubRoiBackend>(); });

    RoiFeatureConfig cfg;
    cfg.model_runtime    = irt::model::ModelRuntime::parse("onnxruntime:cpu");
    cfg.model_precision  = irt::model::ModelPrecision::FP32;
    cfg.patch_size       = 16;

    fs::copy_file(graph_a, target, fs::copy_options::overwrite_existing);
    EXPECT_NO_THROW((void)RoiFeatureEncoder(cfg, target));

    state.mutate = true;
    try
    {
        (void)RoiFeatureEncoder(cfg, target);
        g_state = nullptr;
        fs::remove_all(dir);
        FAIL() << "Expected RoiFeatureEncoder to reject weights replacement during construction";
    }
    catch (const irt::Exception &e)
    {
        g_state = nullptr;
        fs::remove_all(dir);
        EXPECT_EQ(e.code(), irt::Status::INVALID_OPERATION);
        EXPECT_NE(std::string(e.what()).find("changed"), std::string::npos);
    }
}
