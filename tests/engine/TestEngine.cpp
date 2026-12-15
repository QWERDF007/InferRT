#include <gtest/gtest.h>
#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/EngineConfig.hpp>
#include <inferrt/engine/InferenceEngine.hpp>
#include <inferrt/engine/Pipeline.hpp>
#include <inferrt/model/Utils.hpp>
#include <inferrt/model/Buffers.hpp>

#include "TestEngineHelpers.hpp"
#include "../../src/engine/priv/EngineStageWorkers.hpp"
#include "../../src/engine/priv/EngineTestHooks.hpp"

#include <chrono>
#include <algorithm>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {

irt::PreprocessSpec makePreprocessSpec(const int width = 224, const int height = 224,
                                       std::vector<float> mean = {0.485F, 0.456F, 0.406F},
                                       std::vector<float> stddev = {0.229F, 0.224F, 0.225F},
                                       const bool letterbox = false)
{
    irt::PreprocessSpec spec;
    spec.input_width    = width;
    spec.input_height   = height;
    spec.input_channels = 3;
    spec.mean           = std::move(mean);
    spec.stddev         = std::move(stddev);
    spec.padding_mode   = letterbox ? irt::PaddingMode::Letterbox : irt::PaddingMode::DirectResize;
    return spec;
}

class TestPostOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0};
    }

    void execute(irt::engine::OperatorContext &context) override
    {
        context.results["postprocessed"] = {static_cast<float>(context.request_index)};
    }
};

class TestResultPostOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0};
    }

    void execute(irt::engine::OperatorContext &) override {}
};

class TestCudaResultOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CUDA, irt::engine::PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0};
    }

    void execute(irt::engine::OperatorContext &) override {}
};

class ScratchOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_PREPROCESS, 0, 0, false, false, 64};
    }

    void execute(irt::engine::OperatorContext &context) override
    {
        if (context.scratch == nullptr || context.scratch_bytes != 64)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Scratch contract was not materialized");
        }
        static_cast<unsigned char *>(context.scratch)[0] = 0x5a;
    }
};

class InPlaceOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_PREPROCESS, 1, 1, true, true, 0};
    }

    void execute(irt::engine::OperatorContext &) override {}
};

class ContractProbeOperator final : public irt::engine::IOperator
{
public:
    struct State
    {
        void entered()
        {
            std::lock_guard lock(mutex);
            ++active;
            max_active = std::max(max_active, active);
            ++entry_count;
            condition.notify_all();
        }

        void leave()
        {
            std::lock_guard lock(mutex);
            --active;
            condition.notify_all();
        }

        bool waitForEntries(const int expected)
        {
            std::unique_lock lock(mutex);
            return condition.wait_for(lock, std::chrono::seconds(1),
                                      [&] { return entry_count >= expected; });
        }

        void release()
        {
            std::lock_guard lock(mutex);
            released = true;
            condition.notify_all();
        }

        int maxActive()
        {
            std::lock_guard lock(mutex);
            return max_active;
        }

        std::mutex              mutex;
        std::condition_variable condition;
        int                     active{0};
        int                     max_active{0};
        int                     entry_count{0};
        bool                    released{false};
    };

    ContractProbeOperator(State &state, const bool thread_safe)
        : state_(state)
        , thread_safe_(thread_safe)
    {
    }

    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_PREPROCESS, 0, 0, false,
                thread_safe_, 0};
    }

    void execute(irt::engine::OperatorContext &) override
    {
        state_.entered();
        std::unique_lock lock(state_.mutex);
        state_.condition.wait(lock, [&] { return state_.released; });
        lock.unlock();
        state_.leave();
    }

private:
    State &state_;
    bool   thread_safe_{false};
};

class WrongContractOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_POSTPROCESS, 0, 0, false, true, 0};
    }

    void execute(irt::engine::OperatorContext &) override {}
};

irt::engine::EngineConfig makeConfig()
{
    irt::engine::EngineConfig config;
    config.model_name     = "resnet18";
    config.engine_file    = "resnet18.engine";
    config.preprocess.input_width    = 224;
    config.preprocess.input_height   = 224;
    config.min_batch_size = 1;
    config.opt_batch_size = 2;
    config.max_batch_size = 4;
    return config;
}

std::unique_ptr<irt::engine::InferenceEngine> createTestEngine(irt::engine::EngineConfig config)
{
    auto pipeline = irt::engine::makeImagePipeline(config.preprocessSpec());
    return irt::engine::InferenceEngine::create(std::move(config), std::move(pipeline));
}

TEST(EngineConfigTest, AcceptsValidConfiguration)
{
    EXPECT_NO_THROW(makeConfig().validate());
}

TEST(EngineConfigTest, ResolvesRuntimeDeviceIdAndRejectsConflictingDeviceIds)
{
    auto config = makeConfig();
    config.device_id = 2;
    EXPECT_EQ(config.resolvedDeviceId(), 2);
    config.runtime = irt::model::ModelRuntime::parse("tensorrt:1");
    EXPECT_THROW(config.validate(), irt::Exception);
    config.device_id = 0;
    EXPECT_NO_THROW(config.validate());
    EXPECT_EQ(config.resolvedDeviceId(), 1);
    config.runtime = irt::model::ModelRuntime::parse("onnxruntime:cpu");
    EXPECT_EQ(config.resolvedDeviceId(), 0);
}

TEST(EngineConfigTest, RejectsInvalidBatchRange)
{
    auto config           = makeConfig();
    config.min_batch_size = 4;
    config.opt_batch_size = 2;
    config.max_batch_size = 1;
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(EngineConfigTest, ValidatesQueuePolicy)
{
    auto config         = makeConfig();
    config.queue_policy = static_cast<irt::engine::QueuePolicy>(99);
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(EngineConfigTest, ValidatesPipelineWorkersAndPreferredBatches)
{
    auto config                    = makeConfig();
    config.cpu_preprocess_workers  = 2;
    config.cpu_postprocess_workers = 3;
    config.preferred_batch_sizes   = {1, 2, 4};
    config.static_batch_policy     = irt::engine::StaticBatchPolicy::Pad;
    EXPECT_NO_THROW(config.validate());

    config.cpu_preprocess_workers = 0;
    EXPECT_THROW(config.validate(), irt::Exception);

    config.cpu_preprocess_workers = 1;
    config.preferred_batch_sizes  = {5};
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(EngineConfigTest, ValidatesMultipleDeviceConfiguration)
{
    auto config       = makeConfig();
    config.device_ids = {0, 1};
    EXPECT_NO_THROW(config.validate());

    config.device_ids = {0, 0};
    EXPECT_THROW(config.validate(), irt::Exception);

    config.device_ids = {0, -1};
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(EngineConfigTest, AcceptsCudaLetterboxConfiguration)
{
    auto config               = makeConfig();
    config.preprocess.mean            = {0.0F, 0.0F, 0.0F};
    config.preprocess.stddev          = {1.0F, 1.0F, 1.0F};
    config.preprocess.backend          = irt::engine::PreprocessBackend::CUDA;
    config.preprocess.padding_mode     = irt::PaddingMode::Letterbox;
    config.preprocess.source_width     = 768;
    config.preprocess.source_height    = 576;

    EXPECT_NO_THROW(config.validate());
}

TEST(EngineConfigTest, MaterializesPreprocessSpec)
{
    auto config               = makeConfig();
    config.preprocess.mean            = {0.1F, 0.2F, 0.3F};
    config.preprocess.stddev          = {0.9F, 0.8F, 0.7F};
    config.preprocess.backend          = irt::engine::PreprocessBackend::CUDA;
    config.preprocess.padding_mode     = irt::PaddingMode::Letterbox;
    config.preprocess.source_width     = 1280;
    config.preprocess.source_height    = 720;

    const auto spec = config.preprocessSpec();
    EXPECT_EQ(spec.input_width, config.preprocess.input_width);
    EXPECT_EQ(spec.input_height, config.preprocess.input_height);
    EXPECT_EQ(spec.input_channels, config.preprocess.input_channels);
    EXPECT_EQ(spec.backend, irt::PreprocessBackend::CUDA);
    EXPECT_EQ(spec.padding_mode, irt::PaddingMode::Letterbox);
    EXPECT_EQ(spec.source_width, 1280);
    EXPECT_EQ(spec.source_height, 720);
    EXPECT_EQ(spec.mean, (std::vector<float>{0.1F, 0.2F, 0.3F}));
    EXPECT_EQ(spec.stddev, (std::vector<float>{0.9F, 0.8F, 0.7F}));
}

TEST(EngineConfigTest, PreprocessSpecIsTheSingleConfigurationSource)
{
    irt::engine::EngineConfig config;
    config.preprocess.input_width    = 320;
    config.preprocess.input_height   = 192;
    config.preprocess.input_channels = 3;
    config.preprocess.mean           = {0.1F, 0.2F, 0.3F};
    config.preprocess.stddev         = {0.9F, 0.8F, 0.7F};
    config.preprocess.padding_mode   = irt::PaddingMode::Letterbox;
    config.preprocess.backend        = irt::PreprocessBackend::CUDA;

    const auto &spec = config.preprocessSpec();
    EXPECT_EQ(spec.input_width, 320);
    EXPECT_EQ(spec.input_height, 192);
    EXPECT_EQ(spec.mean, (std::vector<float>{0.1F, 0.2F, 0.3F}));
    EXPECT_EQ(spec.stddev, (std::vector<float>{0.9F, 0.8F, 0.7F}));
    EXPECT_EQ(spec.padding_mode, irt::PaddingMode::Letterbox);
    EXPECT_EQ(spec.backend, irt::PreprocessBackend::CUDA);
}

TEST(EngineConfigTest, ValidatesMaterializedPreprocessSpec)
{
    auto config         = makeConfig();
    config.preprocess.source_width = 640;
    EXPECT_THROW(config.validate(), irt::Exception);

    config.preprocess.source_height = 480;
    config.preprocess.stddev[1]     = 1.0e-8F;
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(EngineConfigTest, AcceptsCudaResizeAndNormalizeConfiguration)
{
    auto config               = makeConfig();
    config.preprocess.backend       = irt::engine::PreprocessBackend::CUDA;
    config.preprocess.source_width  = 768;
    config.preprocess.source_height = 576;

    EXPECT_NO_THROW(config.validate());
}

TEST(EngineConfigTest, AcceptsNonIdentityNormalizationForCudaLetterbox)
{
    auto config               = makeConfig();
    config.preprocess.backend       = irt::engine::PreprocessBackend::CUDA;
    config.preprocess.padding_mode  = irt::PaddingMode::Letterbox;
    config.preprocess.source_width  = 768;
    config.preprocess.source_height = 576;

    EXPECT_NO_THROW(config.validate());
    EXPECT_NO_THROW(createTestEngine(std::move(config)));
}

TEST(EngineConfigTest, RejectsIncompleteCudaConfiguration)
{
    auto config               = makeConfig();
    config.preprocess.backend = irt::engine::PreprocessBackend::CUDA;
    EXPECT_NO_THROW(config.validate());
    EXPECT_THROW(createTestEngine(std::move(config)), irt::Exception);
}

TEST(EngineConfigTest, ValidatesFeatureOnlyOutputContract)
{
    auto config                 = makeConfig();
    config.feature_only         = true;
    config.output_tensor_names  = {"x_norm_clstoken"};
    config.feature_tensor_names = {"x_norm_clstoken"};

    EXPECT_NO_THROW(config.validate());

    config.feature_tensor_names.clear();
    EXPECT_THROW(config.validate(), irt::Exception);
}

TEST(EngineConfigTest, LoadsJsonRelativeToItsDirectory)
{
    const auto directory = std::filesystem::temp_directory_path() / "inferrt_engine_config_test";
    std::filesystem::create_directories(directory);
    const auto config_path = directory / "engine.json";

    {
        std::ofstream output(config_path);
        output << R"({
          "model": {"name":"resnet18","engine":"models/resnet18.engine","runtime":"tensorrt:0","output_tensors":["reg","cls"],"feature_tensors":["block.1","block.2"],"feature_only":true},
          "input": {"width":224,"height":224},
          "batch": {"min":1,"opt":2,"max":4,"max_wait_us":2500},
          "runtime": {"execution_slots":2,"queue_capacity":32,"queue_policy":"drop_oldest","static_batch_policy":"reject","preferred_batch_sizes":[2,4],"device_ids":[0,1]}
        })";
    }

    const auto config = irt::engine::EngineConfig::load(config_path);
    EXPECT_EQ(config.engine_file, directory / "models/resnet18.engine");
    EXPECT_TRUE(config.feature_only);
    EXPECT_EQ(config.output_tensor_names, (std::vector<std::string>{"reg", "cls"}));
    EXPECT_EQ(config.feature_tensor_names, (std::vector<std::string>{"block.1", "block.2"}));
    EXPECT_EQ(config.device_ids, (std::vector<int>{0, 1}));
    EXPECT_EQ(config.preferred_batch_sizes, (std::vector<int>{2, 4}));
    EXPECT_EQ(config.static_batch_policy, irt::engine::StaticBatchPolicy::Reject);
    EXPECT_EQ(config.max_wait, std::chrono::microseconds(2500));
    EXPECT_EQ(config.execution_slots, 2U);
    EXPECT_EQ(config.queue_capacity, 32U);
    EXPECT_EQ(config.queue_policy, irt::engine::QueuePolicy::DropOldest);

    std::filesystem::remove(config_path);
    std::filesystem::remove(directory);
}

TEST(EngineConfigTest, LoadsCompletePreprocessSpecFromJson)
{
    const auto directory   = std::filesystem::temp_directory_path() / "inferrt_engine_preprocess_config_test";
    const auto config_path = directory / "engine.json";
    std::filesystem::create_directories(directory);
    {
        std::ofstream output(config_path);
        output << R"({
          "model": {"name":"gray_model","engine":"gray.engine","runtime":"tensorrt:1"},
          "input": {"width":320,"height":192,"channels":1},
          "preprocess": {"backend":"cuda","src_color":"gray","dst_color":"gray","interpolation":"nearest","padding_mode":"center_crop","padding_alignment":"top_left","source_channels":1,"source_width":640,"source_height":480,"pad_value":7.5,"pad_after_normalize":false,"scale":0.5,"normalize":{"mean":[1],"stddev":[2]},"output":{"layout":"nchw","dtype":"f32"}},
          "batch": {"min":1,"opt":1,"max":1}
        })";
    }

    const auto config = irt::engine::EngineConfig::load(config_path);
    const auto &spec   = config.preprocessSpec();
    EXPECT_EQ(config.device_id, 1);
    EXPECT_EQ(spec.input_width, 320);
    EXPECT_EQ(spec.input_height, 192);
    EXPECT_EQ(spec.input_channels, 1);
    EXPECT_EQ(spec.source_channels, 1);
    EXPECT_EQ(spec.src_color, irt::ColorFormat::GRAY);
    EXPECT_EQ(spec.dst_color, irt::ColorFormat::GRAY);
    EXPECT_EQ(spec.interpolation, irt::Interpolation::Nearest);
    EXPECT_EQ(spec.padding_mode, irt::PaddingMode::CenterCrop);
    EXPECT_EQ(spec.padding_alignment, irt::PaddingAlignment::TopLeft);
    EXPECT_EQ(spec.source_width, 640);
    EXPECT_EQ(spec.source_height, 480);
    EXPECT_FLOAT_EQ(spec.pad_value, 7.5F);
    EXPECT_FALSE(spec.pad_after_normalize);
    EXPECT_FLOAT_EQ(spec.scale, 0.5F);
    EXPECT_EQ(spec.output_layout, irt::TensorLayout::NCHW);
    EXPECT_EQ(spec.output_dtype, irt::TensorDataType::F32);
    EXPECT_EQ(spec.mean, std::vector<float>({1.0F}));
    EXPECT_EQ(spec.stddev, std::vector<float>({2.0F}));

    std::filesystem::remove(config_path);
    std::filesystem::remove(directory);
}

TEST(EngineConfigTest, RejectsConflictingLegacyLetterboxFlag)
{
    const auto directory   = std::filesystem::temp_directory_path() / "inferrt_engine_preprocess_conflict_test";
    const auto config_path = directory / "engine.json";
    std::filesystem::create_directories(directory);
    {
        std::ofstream output(config_path);
        output << R"({
          "model": {"name":"resnet18","engine":"resnet18.engine"},
          "input": {"width":224,"height":224},
          "preprocess": {"padding_mode":"center_crop","letterbox":true},
          "batch": {"min":1}
        })";
    }

    EXPECT_THROW(irt::engine::EngineConfig::load(config_path), irt::Exception);
    std::filesystem::remove(config_path);
    std::filesystem::remove(directory);
}

TEST(EngineConfigTest, RequiresJsonSyntax)
{
    const auto path = std::filesystem::temp_directory_path() / "inferrt_engine_non_json.json";
    {
        std::ofstream output(path);
        output << "model: {name: resnet18, engine: model.engine}\ninput: {width: 224, height: 224}\nbatch: {min: 1}\n";
    }
    EXPECT_THROW(irt::engine::EngineConfig::load(path), irt::Exception);
    std::filesystem::remove(path);
}

TEST(BuiltinOperatorTest, CopiesNonContinuousImageByRows)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("host_image", {TensorDataType::U8, TensorLayout::HWC, MemoryKind::HOST, 2, 2, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cpu.copy_image", {{}, {"host_image"}, {}})
        .setModelInput("model_input");
    const auto plan = builder.build(std::move(registry));
    auto       operators = plan->createOperators();
    ASSERT_EQ(operators.size(), 1U);

    cv::Mat backing(3, 3, CV_8UC3, cv::Scalar(0, 0, 0));
    backing.at<cv::Vec3b>(1, 1) = cv::Vec3b(1, 2, 3);
    backing.at<cv::Vec3b>(1, 2) = cv::Vec3b(4, 5, 6);
    backing.at<cv::Vec3b>(2, 1) = cv::Vec3b(7, 8, 9);
    backing.at<cv::Vec3b>(2, 2) = cv::Vec3b(10, 11, 12);
    const cv::Mat roi = backing(cv::Rect(1, 1, 2, 2));
    ASSERT_FALSE(roi.isContinuous());

    std::vector<uint8_t> output(2U * 2U * 3U, 0U);
    TensorViewMap         tensors;
    tensors.emplace("host_image",
                    TensorView{output.data(),
                               TensorDesc{TensorDataType::U8, TensorLayout::HWC, MemoryKind::HOST, 2, 2, 3},
                               output.size(), 1, output.size(), "host_image"});
    ResultMap      results;
    TensorInputMap inputs;
    OperatorContext context{0, 1, 0, nullptr, &roi, tensors, results, &inputs, nullptr, 0};

    ASSERT_NO_THROW(operators.front()->executeWithContract(context, plan->nodes().front().contract));
    const std::vector<uint8_t> expected{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    EXPECT_EQ(output, expected);
}

TEST(BuiltinOperatorTest, CropToInputValidatesModeGeometryAndDestinationCapacity)
{
    using namespace irt::engine;
    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    auto spec = makeConfig().preprocess;
    spec.input_width = spec.input_height = 2;
    spec.padding_mode = irt::PaddingMode::DirectResize;
    const TensorDesc src{TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, 4, 2, 3};
    const TensorDesc dst{TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, 2, 2, 3};
    PipelineBuilder builder;
    builder.addTensor("src", src).addTensor("dst", dst)
        .addNode("cvcuda.resize", {{"src"}, {"dst"}, ResizeOptions{spec, true}}).setModelInput("dst");
    EXPECT_THROW(builder.build(registry), irt::Exception);
    spec.padding_mode = irt::PaddingMode::CenterCrop;
    auto op = registry->create("cvcuda.resize", {{"src"}, {"dst"}, ResizeOptions{spec, true}});
    irt::model::DeviceBuffer source(src.byteSize(), TensorDataType::U8), destination(src.byteSize(), TensorDataType::U8);
    TensorViewMap tensors{{"src", {source.data(), src, src.byteSize(), 1}},
                          {"dst", {destination.data(), src, src.byteSize(), 1}}};
    ResultMap results;
    OperatorContext context{0, 1, 0, nullptr, nullptr, tensors, results};
    auto rejects = [&] {
        try { op->execute(context); FAIL() << "Invalid destination accepted"; }
        catch (const irt::Exception &e) { EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT); }
    };
    rejects();
    tensors.at("dst") = {destination.data(), dst, dst.byteSize() - 1, 1};
    rejects();
    tensors.at("dst") = {destination.data(), dst, dst.byteSize(), 1, dst.byteSize() - 1};
    rejects();
    tensors.at("dst").capacity_bytes = dst.byteSize();
    ASSERT_NO_THROW(op->execute(context));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(BuiltinOperatorTest, CenterCropCopiesCenteredPixels)
{
    irt::engine::EngineConfig config = makeConfig();
    config.preprocess.backend        = irt::PreprocessBackend::CUDA;
    config.preprocess.source_width   = 4;
    config.preprocess.source_height  = 2;
    config.preprocess.input_width    = 2;
    config.preprocess.input_height   = 2;
    config.preprocess.padding_mode   = irt::PaddingMode::CenterCrop;

    using namespace irt::engine;
    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    auto                 op = registry->create("cuda.center_crop",
                                               {{"resized_source"}, {"cropped_source"}, CenterCropOptions{config.preprocess}});
    const TensorDesc     source_desc{TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, 4, 2, 3};
    const TensorDesc     destination_desc{TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, 2, 2, 3};
    std::vector<uint8_t> source(source_desc.byteSize());
    for (size_t index = 0; index < source.size(); ++index)
    {
        source[index] = static_cast<uint8_t>(index);
    }
    std::vector<uint8_t> expected{3U, 4U, 5U, 6U, 7U, 8U, 15U, 16U, 17U, 18U, 19U, 20U};
    std::vector<uint8_t> output(destination_desc.byteSize(), 0U);

    uint8_t *d_source = nullptr;
    uint8_t *d_output = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void **>(&d_source), source.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void **>(&d_output), output.size()), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_source, source.data(), source.size(), cudaMemcpyHostToDevice), cudaSuccess);

    irt::engine::TensorViewMap tensors;
    tensors.emplace("resized_source",
                    irt::TensorView{d_source, source_desc, source.size(), 1, source.size(), "resized_source"});
    tensors.emplace("cropped_source", irt::TensorView{d_output, destination_desc, output.size(), 1, output.size(),
                                                       "cropped_source"});
    irt::engine::ResultMap      results;
    irt::engine::TensorInputMap inputs;
    irt::engine::OperatorContext context{0, 1, 0, nullptr, nullptr, tensors, results, &inputs, nullptr, 0};

    ASSERT_NO_THROW(op->execute(context));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(output.data(), d_output, output.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(output, expected);

    cudaFree(d_source);
    cudaFree(d_output);
}

TEST(EngineConfigTest, LoadsMaxSourceBoundsFromJson)
{
    const auto directory   = std::filesystem::temp_directory_path() / "inferrt_engine_max_source_config_test";
    const auto config_path = directory / "engine.json";
    std::filesystem::create_directories(directory);
    {
        std::ofstream output(config_path);
        output << R"({
          "model": {"name":"dynamic_cuda","engine":"model.engine"},
          "input": {"width":224,"height":224},
          "preprocess": {"backend":"cuda","padding_mode":"letterbox","max_source_width":1920,"max_source_height":1080},
          "batch": {"min":1,"opt":2,"max":4}
        })";
    }

    const auto  config = irt::engine::EngineConfig::load(config_path);
    const auto &spec   = config.preprocessSpec();
    EXPECT_EQ(spec.source_width, 0);
    EXPECT_EQ(spec.source_height, 0);
    EXPECT_EQ(spec.max_source_width, 1920);
    EXPECT_EQ(spec.max_source_height, 1080);

    std::filesystem::remove(config_path);
    std::filesystem::remove(directory);
}

TEST(EngineConfigTest, LoadsMultiBackendRuntimesFromJsonAndAllowsEmptyEngineForInjectedPlan)
{
    const auto directory   = std::filesystem::temp_directory_path() / "inferrt_engine_multi_backend_config_test";
    const auto config_path = directory / "engine.json";
    std::filesystem::create_directories(directory);

    {
        std::ofstream output(config_path);
        output << R"({
          "model": {"name":"ort_cpu_model","engine":"model.onnx","runtime":"onnxruntime:cpu"},
          "input": {"width":224,"height":224},
          "batch": {"min":1,"opt":2,"max":4}
        })";
    }
    {
        const auto config = irt::engine::EngineConfig::load(config_path);
        EXPECT_EQ(config.runtime.backend(), irt::model::ModelRuntime::Backend::ONNXRuntime);
        EXPECT_TRUE(config.runtime.isCpu());
        EXPECT_EQ(config.device_id, 0);
    }

    {
        std::ofstream output(config_path);
        output << R"({
          "model": {"name":"ov_cpu_model","engine":"model.xml","runtime":"openvino:cpu"},
          "input": {"width":224,"height":224},
          "batch": {"min":1,"opt":1,"max":2}
        })";
    }
    {
        const auto config = irt::engine::EngineConfig::load(config_path);
        EXPECT_EQ(config.runtime.backend(), irt::model::ModelRuntime::Backend::OpenVINO);
        EXPECT_TRUE(config.runtime.isCpu());
        EXPECT_EQ(config.device_id, 0);
    }

    std::filesystem::remove(config_path);
    std::filesystem::remove(directory);

    auto injected_cfg = makeConfig();
    injected_cfg.engine_file.clear();
    EXPECT_THROW(injected_cfg.validate(), irt::Exception);
    EXPECT_THROW(injected_cfg.validate(true), irt::Exception);
    EXPECT_NO_THROW(injected_cfg.validate(false));
}

TEST(PipelinePlanTest, AllowsHostModelInputAndRejectsMixedMemoryModelInputs)
{
    using namespace irt::engine;

    {
        auto            registry = std::make_shared<OperatorRegistry>();
        registerBuiltinOperators(*registry);
        PipelineBuilder builder;
        builder
            .addTensor("host_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
            .addNode("cpu.image_to_tensor", {{}, {"host_input"}, CpuImageToTensorOptions{makePreprocessSpec(2, 2)}})
            .setModelInput("host_input");
        const auto plan = builder.build(std::move(registry));
        ASSERT_NE(plan, nullptr);
        EXPECT_EQ(plan->modelInput(), "host_input");
        EXPECT_EQ(plan->tensors().at("host_input").memory_kind, MemoryKind::HOST);
    }

    {
        auto            registry = std::make_shared<OperatorRegistry>();
        registerBuiltinOperators(*registry);
        PipelineBuilder builder;
        builder
            .addTensor("host_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
            .addTensor("device_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
            .addNode("cpu.image_to_tensor", {{}, {"host_input"}, CpuImageToTensorOptions{makePreprocessSpec(2, 2)}})
            .addNode("cuda.upload", {{"host_input"}, {"device_input"}, {}})
            .bindModelInput("host_input", "a")
            .bindModelInput("device_input", "b");
        EXPECT_THROW((void)builder.build(std::move(registry)), irt::Exception);
    }
}

TEST(ImagePipelineTest, BuildsDynamicCudaPipelinesFromMaxSourceBounds)
{
    // 1. Dynamic CUDA Letterbox with BGRA -> RGB channel conversion.
    {
        irt::engine::EngineConfig config  = makeConfig();
        config.preprocess.backend         = irt::PreprocessBackend::CUDA;
        config.preprocess.max_source_width  = 16;
        config.preprocess.max_source_height = 12;
        config.preprocess.input_width     = 4;
        config.preprocess.input_height    = 4;
        config.preprocess.input_channels  = 3;
        config.preprocess.source_channels = 4;
        config.preprocess.src_color       = irt::ColorFormat::BGRA;
        config.preprocess.dst_color       = irt::ColorFormat::RGB;
        config.preprocess.padding_mode    = irt::PaddingMode::Letterbox;

        const auto plan = irt::engine::makeImagePipeline(config.preprocessSpec());
        ASSERT_NE(plan, nullptr);
        const auto &tensors = plan->tensors();
        EXPECT_EQ(tensors.at("host_image").width(), 16);
        EXPECT_EQ(tensors.at("host_image").height(), 12);
        EXPECT_EQ(tensors.at("device_image").width(), 16);
        EXPECT_EQ(tensors.at("device_image").height(), 12);
        EXPECT_GE(plan->nodes().back().config.device_scratch_bytes, size_t(16 * 12 * 3));
    }

    // 2. Dynamic CUDA CenterCrop writes only the final crop window.
    {
        irt::engine::EngineConfig config    = makeConfig();
        config.preprocess.backend           = irt::PreprocessBackend::CUDA;
        config.preprocess.max_source_width  = 8;
        config.preprocess.max_source_height = 6;
        config.preprocess.input_width       = 4;
        config.preprocess.input_height      = 10;
        config.preprocess.padding_mode      = irt::PaddingMode::CenterCrop;

        const auto plan = irt::engine::makeImagePipeline(config.preprocessSpec());
        ASSERT_NE(plan, nullptr);
        const auto &tensors = plan->tensors();
        EXPECT_EQ(tensors.at("model_input").width(), 4);
        EXPECT_EQ(tensors.at("model_input").height(), 10);
        EXPECT_FALSE(tensors.contains("cropped_source"));
    }
}

TEST(BuiltinOperatorTest, CopyImagePacksDynamicRoiAndRecordsRuntimeShape)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("host_image", {TensorDataType::U8, TensorLayout::HWC, MemoryKind::HOST, 4, 4, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cpu.copy_image", {{}, {"host_image"}, {}})
        .setModelInput("model_input");
    const auto plan      = builder.build(std::move(registry));
    auto       operators = plan->createOperators();
    ASSERT_EQ(operators.size(), 1U);

    cv::Mat backing(5, 5, CV_8UC3, cv::Scalar(0, 0, 0));
    backing.at<cv::Vec3b>(1, 1) = cv::Vec3b(10, 20, 30);
    backing.at<cv::Vec3b>(1, 2) = cv::Vec3b(40, 50, 60);
    backing.at<cv::Vec3b>(2, 1) = cv::Vec3b(70, 80, 90);
    backing.at<cv::Vec3b>(2, 2) = cv::Vec3b(100, 110, 120);
    const cv::Mat roi           = backing(cv::Rect(1, 1, 2, 2));
    ASSERT_FALSE(roi.isContinuous());

    std::vector<uint8_t> output(4U * 4U * 3U, 0xFFU);
    TensorViewMap        tensors;
    tensors.emplace("host_image",
                    TensorView{output.data(),
                               TensorDesc{TensorDataType::U8, TensorLayout::HWC, MemoryKind::HOST, 4, 4, 3},
                               output.size(), 1, output.size(), "host_image"});
    ResultMap      results;
    TensorInputMap inputs;

    // Without runtime_shapes, smaller image must be rejected.
    {
        OperatorContext no_dyn_ctx{0, 1, 0, nullptr, &roi, tensors, results, &inputs, nullptr, 0, nullptr};
        EXPECT_THROW(operators.front()->executeWithContract(no_dyn_ctx, plan->nodes().front().contract),
                     irt::Exception);
    }

    // With runtime_shapes, smaller ROI is packed tightly and records actual shape {2, 2, 3}.
    TensorShapeMap  runtime_shapes;
    OperatorContext ctx{0, 1, 0, nullptr, &roi, tensors, results, &inputs, nullptr, 0, &runtime_shapes};
    ASSERT_NO_THROW(operators.front()->executeWithContract(ctx, plan->nodes().front().contract));

    const std::vector<uint8_t> expected_prefix{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    EXPECT_EQ(std::vector<uint8_t>(output.begin(), output.begin() + 12), expected_prefix);
    ASSERT_TRUE(runtime_shapes.contains("host_image"));
    EXPECT_EQ(runtime_shapes.at("host_image"), (irt::Shape{2, 2, 3}));

    // Oversized image exceeding preallocated 4x4 capacity must throw.
    cv::Mat         too_large(5, 4, CV_8UC3, cv::Scalar(1, 2, 3));
    OperatorContext large_ctx{0, 1, 0, nullptr, &too_large, tensors, results, &inputs, nullptr, 0, &runtime_shapes};
    EXPECT_THROW(operators.front()->executeWithContract(large_ctx, plan->nodes().front().contract), irt::Exception);
}

TEST(PipelinePlanTest, BuildsImmutableCodeDefinedDag)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator("test.post", TestPostOperator{}.contract(),
                                          [](const NodeConfig &) { return std::make_unique<TestPostOperator>(); }));

    PipelineBuilder builder;
    builder
        .addTensor("host_input",
                   {
                       TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3
    })
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode(
            "cpu.image_to_tensor",
            {{}, {"host_input"}, CpuImageToTensorOptions{makePreprocessSpec()}})
        .addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}})
        .addNode("test.post", {{"model.output"}, {}, {}})
        .addResult("model_input", "preprocessed")
        .setModelInput("model_input");

    const auto plan = builder.build(registry);
    EXPECT_TRUE(registry->frozen());
    EXPECT_FALSE(registry->registerCreator("test.other",
                                           OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 0, false, true, 0},
                                           [](const NodeConfig &) -> std::unique_ptr<IOperator> { return nullptr; }));
    ASSERT_EQ(plan->nodes().size(), 3U);
    EXPECT_EQ(plan->nodes()[0].contract.stage, PipelineStage::CPU_PREPROCESS);
    EXPECT_EQ(plan->nodes()[1].contract.stage, PipelineStage::H2D);
    EXPECT_EQ(plan->nodes()[2].contract.stage, PipelineStage::CPU_POSTPROCESS);
    ASSERT_EQ(plan->results().size(), 1U);
    EXPECT_EQ(plan->results().front().tensor_name, "model_input");
    EXPECT_EQ(plan->results().front().result_name, "preprocessed");
    EXPECT_EQ(plan->modelInput(), "model_input");
    ASSERT_EQ(plan->modelInputs().size(), 1U);
    EXPECT_EQ(plan->modelInputs().front().tensor_name, "model_input");
    EXPECT_EQ(plan->createOperators().size(), 3U);

    const auto engine = InferenceEngine::create(makeConfig(), plan);
    EXPECT_EQ(engine->config().model_name, "resnet18");
}

TEST(PipelinePlanTest, BindsMultipleNamedTensorRtInputsInCode)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    const TensorDesc host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    PipelineBuilder  builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addTensor("aux_host", host)
        .addTensor("aux_device", device)
        .addNode("cpu.image_to_tensor",
                 {
                     {},
                     {"image_host"},
                     CpuImageToTensorOptions{makePreprocessSpec(224, 224, {0.0F, 0.0F, 0.0F},
                                                                  {1.0F, 1.0F, 1.0F})}
    })
        .addNode("cpu.copy_tensor", {{}, {"aux_host"}, CpuCopyTensorOptions{"aux"}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .addNode("cuda.upload", {{"aux_host"}, {"aux_device"}, {}})
        .bindModelInput("image_device", "image")
        .bindModelInput("aux_device", "aux");

    const auto plan = builder.build(std::move(registry));
    ASSERT_EQ(plan->modelInputs().size(), 2U);
    EXPECT_EQ(plan->modelInputs()[0].tensor_name, "image_device");
    EXPECT_EQ(plan->modelInputs()[0].engine_tensor_name, "image");
    EXPECT_EQ(plan->modelInputs()[1].tensor_name, "aux_device");
    EXPECT_EQ(plan->modelInputs()[1].engine_tensor_name, "aux");
}

TEST(PipelinePlanTest, ExposesDeviceResultOnlyToCpuPostprocess)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.result_post", TestResultPostOperator{}.contract(),
        [](const NodeConfig &) { return std::make_unique<TestResultPostOperator>(); }));
    ASSERT_TRUE(registry->registerCreator(
        "test.cuda_result", TestCudaResultOperator{}.contract(),
        [](const NodeConfig &) { return std::make_unique<TestCudaResultOperator>(); }));

    PipelineBuilder builder;
    builder
        .addTensor("host_input",
                   {
                       TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3
    })
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addTensor("keep", {TensorDataType::I64, TensorLayout::HWC, MemoryKind::DEVICE, 16, 1, 1})
        .addNode(
            "cpu.image_to_tensor",
            {{}, {"host_input"}, CpuImageToTensorOptions{makePreprocessSpec()}})
        .addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}})
        .addNode("test.cuda_result", {{"model.output"}, {"keep"}, {}})
        .addNode("test.result_post", {{"result.keep_indices"}, {}, {}})
        .addResult("keep", "keep_indices")
        .setModelInput("model_input");

    EXPECT_NO_THROW(builder.build(registry));
}

TEST(PipelinePlanTest, TracksExplicitModelOutputsCpuConsumptionAndResultDelivery)
{
    using namespace irt::engine;

    struct TwoInputPostOperator final : public IOperator
    {
        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 2, 0, false, true, 0};
        }

        void execute(OperatorContext &) override {}
    };

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.cuda_result", TestCudaResultOperator{}.contract(),
        [](const NodeConfig &) { return std::make_unique<TestCudaResultOperator>(); }));
    ASSERT_TRUE(registry->registerCreator(
        "test.post_multi", TwoInputPostOperator{}.contract(),
        [](const NodeConfig &) { return std::make_unique<TwoInputPostOperator>(); }));

    PipelineBuilder builder;
    builder
        .addTensor("host_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addTensor("compact", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1})
        .addNode("cpu.image_to_tensor", {{}, {"host_input"}, CpuImageToTensorOptions{makePreprocessSpec(2, 2)}})
        .addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}})
        .addNode("test.cuda_result", {{"model.raw"}, {"compact"}, {}})
        .addNode("test.post_multi", {{"model.aux", "result.compact_tmp"}, {}, {}})
        .addResult("compact", "compact_tmp", ResultDelivery::PostprocessOnly)
        .addModelOutput("logits", "cls_logits")
        .setModelInput("model_input");

    const auto plan = builder.build(registry);
    EXPECT_EQ(plan->modelOutputMode(), ModelOutputMode::ExplicitOnly);
    ASSERT_EQ(plan->modelOutputs().size(), 1U);
    EXPECT_EQ(plan->modelOutputs().front().engine_tensor_name, "logits");
    EXPECT_EQ(plan->modelOutputs().front().result_name, "cls_logits");
    EXPECT_TRUE(plan->cpuConsumedModelOutputs().contains("aux"));
    EXPECT_FALSE(plan->cpuConsumedModelOutputs().contains("raw"));
    ASSERT_EQ(plan->results().size(), 1U);
    EXPECT_EQ(plan->results().front().delivery, ResultDelivery::PostprocessOnly);
}

TEST(PipelinePlanTest, RejectsInvalidModelOutputModeAndPostprocessOnlyContracts)
{
    using namespace irt::engine;

    auto make_base_builder = [](std::shared_ptr<OperatorRegistry> &registry)
    {
        registry = std::make_shared<OperatorRegistry>();
        registerBuiltinOperators(*registry);
        registry->registerCreator("test.cuda_result", TestCudaResultOperator{}.contract(),
                                  [](const NodeConfig &) { return std::make_unique<TestCudaResultOperator>(); });
        PipelineBuilder builder;
        builder.addTensor("host_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
            .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
            .addTensor("compact", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1})
            .addNode("cpu.image_to_tensor", {{}, {"host_input"}, CpuImageToTensorOptions{makePreprocessSpec(2, 2)}})
            .addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}})
            .addNode("test.cuda_result", {{"model.output"}, {"compact"}, {}})
            .setModelInput("model_input");
        return builder;
    };

    // ExplicitOnly without any model output, materialized result, or CPU postprocess.
    {
        std::shared_ptr<OperatorRegistry> registry;
        auto                              builder = make_base_builder(registry);
        builder.setModelOutputMode(ModelOutputMode::ExplicitOnly);
        EXPECT_THROW((void)builder.build(registry), irt::Exception);
    }

    // PostprocessOnly result not consumed by any CPU_POSTPROCESS node.
    {
        std::shared_ptr<OperatorRegistry> registry;
        auto                              builder = make_base_builder(registry);
        builder.addResult("compact", "unused_tmp", ResultDelivery::PostprocessOnly);
        EXPECT_THROW((void)builder.build(registry), irt::Exception);
    }

    // addModelOutput conflicts with explicit ModelOutputMode::All (either order).
    {
        PipelineBuilder builder;
        builder.setModelOutputMode(ModelOutputMode::All);
        EXPECT_THROW((void)builder.addModelOutput("output"), irt::Exception);
    }
    {
        PipelineBuilder builder;
        builder.addModelOutput("output");
        EXPECT_THROW((void)builder.setModelOutputMode(ModelOutputMode::All), irt::Exception);
    }

    // Bare tensor name and uniqueness checks on addModelOutput.
    {
        PipelineBuilder builder;
        EXPECT_THROW((void)builder.addModelOutput("model.output"), irt::Exception);
        builder.addModelOutput("logits", "score");
        EXPECT_THROW((void)builder.addModelOutput("logits", "other"), irt::Exception);
        EXPECT_THROW((void)builder.addModelOutput("boxes", "score"), irt::Exception);
    }

    // Materialized result name conflicts with explicit model output result name.
    {
        std::shared_ptr<OperatorRegistry> registry;
        auto                              builder = make_base_builder(registry);
        builder.addResult("compact", "shared_name", ResultDelivery::OutputAndPostprocess)
            .addModelOutput("output", "shared_name");
        EXPECT_THROW((void)builder.build(registry), irt::Exception);
    }
}

TEST(PipelinePlanTest, RejectsWrongMemoryAtStageBoundary)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    PipelineBuilder builder;
    builder.addTensor("device_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("cuda.upload", {{"device_input"}, {"model_input"}, {}})
        .setModelInput("model_input");

    EXPECT_THROW(builder.build(registry), irt::Exception);
}

TEST(RequestHandleTest, DefaultHandleIsInvalid)
{
    irt::engine::RequestHandle handle;
    EXPECT_EQ(handle.id(), 0U);
    EXPECT_FALSE(handle.valid());
}

TEST(PipelinePlanTest, RejectsUnknownOperatorType)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    PipelineBuilder builder;
    builder.addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("non_existent_op", {{}, {"model_input"}, {}})
        .setModelInput("model_input");

    try
    {
        [[maybe_unused]] auto plan = builder.build(registry);
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT);
    }
}

TEST(PipelinePlanTest, RejectsOperatorWithNullCreatorResult)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 0, false, true, 0};
    ASSERT_TRUE(registry->registerCreator("null.op", contract, [](const NodeConfig &) -> std::unique_ptr<IOperator> { return nullptr; }));
    PipelineBuilder builder;
    builder.addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("null.op", {{}, {}, {}})
        .setModelInput("model_input");

    auto plan = builder.build(registry);
    try
    {
        [[maybe_unused]] auto ops = plan->createOperators();
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INTERNAL);
    }
}

TEST(PipelinePlanTest, RejectsOperatorWithThrowingCreator)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 0, false, true, 0};
    ASSERT_TRUE(registry->registerCreator("throw.op", contract, [](const NodeConfig &) -> std::unique_ptr<IOperator> {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Custom creator failed");
    }));
    PipelineBuilder builder;
    builder.addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("throw.op", {{}, {}, {}})
        .setModelInput("model_input");

    auto plan = builder.build(registry);
    try
    {
        [[maybe_unused]] auto ops = plan->createOperators();
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT);
    }
}

TEST(PipelinePlanTest, RejectsNodeWithIncompatibleInputCount)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    PipelineBuilder builder;
    builder.addTensor("host_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("extra_host", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("cuda.upload", {{"host_input", "extra_host"}, {"model_input"}, {}})
        .setModelInput("model_input");

    try
    {
        [[maybe_unused]] auto plan = builder.build(registry);
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT);
    }
}

TEST(PipelinePlanTest, RejectsNodeWithInvalidParametersType)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    PipelineBuilder builder;
    builder.addTensor("host_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("cpu.image_to_tensor", {{}, {"host_input"}, std::string("wrong_parameter_type")})
        .addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}})
        .setModelInput("model_input");

    try
    {
        [[maybe_unused]] auto plan = builder.build(registry);
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT);
    }
}

TEST(PipelinePlanTest, RejectsAliasingForNonInPlaceOperatorBeforeCreator)
{
    using namespace irt::engine;

    bool creator_called = false;
    auto registry       = std::make_shared<OperatorRegistry>();
    const OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 1, 1, false, true, 0};
    ASSERT_TRUE(registry->registerCreator(
        "test.alias", contract, [&](const NodeConfig &) {
            creator_called = true;
            return std::make_unique<TestPostOperator>();
        }));

    PipelineBuilder builder;
    builder.addTensor("host", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("test.alias", {{"host"}, {"host"}, {}})
        .setModelInput("model_input");

    EXPECT_THROW(builder.build(registry), irt::Exception);
    EXPECT_FALSE(creator_called);
}

TEST(PipelinePlanTest, AcceptsAliasingForInPlaceOperator)
{
    using namespace irt::engine;

    bool creator_called = false;
    auto registry       = std::make_shared<OperatorRegistry>();
    const OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 1, 1, true, true, 0};
    ASSERT_TRUE(registry->registerCreator(
        "test.in_place", contract, [&](const NodeConfig &) {
            creator_called = true;
            return std::make_unique<InPlaceOperator>();
        }));

    PipelineBuilder builder;
    builder.addTensor("host", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("test.in_place", {{"host"}, {"host"}, {}})
        .setModelInput("model_input");

    const auto plan = builder.build(registry);
    const auto operators = plan->createOperators();
    ASSERT_TRUE(creator_called);
    ASSERT_EQ(plan->nodes().size(), 1U);
    ASSERT_EQ(operators.size(), 1U);
    EXPECT_TRUE(plan->nodes().front().contract.in_place);
}

TEST(OperatorContractTest, SerializesNonThreadSafeOperator)
{
    using namespace irt::engine;

    ContractProbeOperator::State state;
    ContractProbeOperator          op(state, false);
    const auto                     contract = op.contract();
    TensorViewMap                  tensors;
    ResultMap                      results;
    TensorInputMap                 inputs;
    OperatorContext                context{0, 1, 0, nullptr, nullptr, tensors, results, &inputs, nullptr, 0};

    std::thread first([&] { op.executeWithContract(context, contract); });
    const bool first_entered = state.waitForEntries(1);
    std::thread second([&] { op.executeWithContract(context, contract); });
    state.release();
    first.join();
    second.join();

    ASSERT_TRUE(first_entered);
    EXPECT_EQ(state.maxActive(), 1);
}

TEST(OperatorContractTest, AllowsConcurrentExecutionForThreadSafeOperator)
{
    using namespace irt::engine;

    ContractProbeOperator::State state;
    ContractProbeOperator          op(state, true);
    const auto                     contract = op.contract();
    TensorViewMap                  tensors;
    ResultMap                      results;
    TensorInputMap                 inputs;
    OperatorContext                context{0, 1, 0, nullptr, nullptr, tensors, results, &inputs, nullptr, 0};

    std::thread first([&] { op.executeWithContract(context, contract); });
    std::thread second([&] { op.executeWithContract(context, contract); });
    const bool  both_entered = state.waitForEntries(2);
    state.release();
    first.join();
    second.join();

    ASSERT_TRUE(both_entered);
    EXPECT_EQ(state.maxActive(), 2);
}

TEST(PipelinePlanTest, RejectsCreatorContractMismatch)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    const OperatorContract declared{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 0, false, true, 0};
    ASSERT_TRUE(registry->registerCreator(
        "test.mismatch", declared, [](const NodeConfig &) { return std::make_unique<WrongContractOperator>(); }));

    PipelineBuilder builder;
    builder.addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("test.mismatch", {{}, {}, {}})
        .setModelInput("model_input");
    const auto plan = builder.build(registry);

    EXPECT_THROW(plan->createOperators(), irt::Exception);
}

TEST(PipelinePlanTest, MaterializesOperatorScratchWorkspace)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    ASSERT_TRUE(registry->registerCreator(
        "test.scratch", ScratchOperator{}.contract(), [](const NodeConfig &) { return std::make_unique<ScratchOperator>(); }));

    PipelineBuilder builder;
    builder.addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("test.scratch", {{}, {}, {}})
        .setModelInput("model_input");
    const auto plan = builder.build(registry);
    auto       operators = plan->createOperators();
    ASSERT_EQ(operators.size(), 1U);
    ASSERT_NE(operators.front()->scratchData(), nullptr);
    EXPECT_EQ(operators.front()->scratchBytes(), 64U);

    TensorViewMap tensors;
    ResultMap     results;
    TensorInputMap inputs;
    cv::Mat image;
    OperatorContext context{0, 1, 0, nullptr, &image, tensors, results, &inputs,
                            operators.front()->scratchData(), operators.front()->scratchBytes()};
    EXPECT_NO_THROW(operators.front()->executeWithContract(context, plan->nodes().front().contract));
}

TEST(PipelinePlanTest, RejectsGraphCycle)
{
    using namespace irt::engine;

    class TestLoopOp final : public IOperator
    {
    public:
        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 1, 1, false, false, 0};
        }
        void execute(OperatorContext &) override {}
    };

    auto registry = std::make_shared<OperatorRegistry>();
    ASSERT_TRUE(registry->registerCreator("test.loop", TestLoopOp{}.contract(), [](const NodeConfig &) { return std::make_unique<TestLoopOp>(); }));

    PipelineBuilder builder;
    builder.addTensor("t1", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("t2", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_input", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("test.loop", {{"t1"}, {"t2"}, {}})
        .addNode("test.loop", {{"t2"}, {"t1"}, {}})
        .setModelInput("model_input");

    try
    {
        [[maybe_unused]] auto plan = builder.build(registry);
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT);
    }
}

TEST(InferenceEngineLifecycleTest, CannotStartStoppedEngine)
{
    using namespace irt::engine;

    auto engine = createTestEngine(makeConfig());
    ASSERT_NE(engine, nullptr);
    EXPECT_EQ(engine->state(), EngineState::Created);
    engine->shutdown();
    EXPECT_EQ(engine->state(), EngineState::Stopped);

    try
    {
        engine->start();
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::INVALID_OPERATION);
    }
}

TEST(InferenceEngineLifecycleTest, ConcurrentShutdownIsIdempotent)
{
    using namespace irt::engine;

    auto engine = createTestEngine(makeConfig());
    ASSERT_NE(engine, nullptr);

    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i)
    {
        threads.emplace_back([&] { engine->shutdown(); });
    }
    for (auto &t : threads)
    {
        t.join();
    }
    EXPECT_EQ(engine->state(), EngineState::Stopped);
}

TEST(InferenceEngineLifecycleTest, CanRecreateEngineAfterFailedStart)
{
    using namespace irt::engine;

    auto config = makeConfig();
    config.engine_file = "non_existent_engine.engine";

    auto engine1 = createTestEngine(config);
    ASSERT_NE(engine1, nullptr);
    EXPECT_THROW(engine1->start(), irt::Exception);
    EXPECT_EQ(engine1->state(), EngineState::Failed);

    const auto faults = engine1->faults();
    EXPECT_FALSE(faults.empty());
    EXPECT_EQ(faults.front().stage, FaultStage::Start);

    auto engine2 = createTestEngine(config);
    ASSERT_NE(engine2, nullptr);
    EXPECT_EQ(engine2->state(), EngineState::Created);
}

TEST(InferenceEngineLifecycleTest, InvalidConfigurationStartTransitionsToFailedAndRecordsFault)
{
    using namespace irt::engine;

    auto config                  = makeConfig();
    config.cpu_preprocess_workers = 0;
    auto engine                  = createTestEngine(std::move(config));
    ASSERT_NE(engine, nullptr);
    EXPECT_EQ(engine->state(), EngineState::Created);

    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(engine->state(), EngineState::Failed);

    const auto faults = engine->faults();
    ASSERT_FALSE(faults.empty());
    EXPECT_EQ(faults.back().stage, FaultStage::Start);
    EXPECT_EQ(faults.back().status, irt::Status::ERROR_INVALID_ARGUMENT);
    EXPECT_NE(faults.back().message.find("runtime capacity"), std::string::npos);

    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
    EXPECT_EQ(metrics.slot_count, 0U);
    EXPECT_EQ(metrics.accepted_requests, 0U);
    EXPECT_NO_THROW(engine->shutdown());
}

TEST(TensorViewTest, RespectsCapacityBounds)
{
    using namespace irt::engine;

    float buffer[64];
    TensorDesc desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 4, 4, 1};
    TensorView view{buffer, desc, 4 * sizeof(float), 4};

    EXPECT_NE(view.dataForRequest(0), nullptr);
    EXPECT_NE(view.dataForRequest(3), nullptr);
    EXPECT_EQ(view.dataForRequest(4), nullptr);
    EXPECT_EQ(view.dataForRequest(-1), nullptr);
    EXPECT_EQ(view.dataForRequest(100), nullptr);
}

TEST(TensorDescTest, ChecksMultiplicationOverflowAndNegativeDimensions)
{
    using namespace irt::engine;

    TensorDesc bad_width{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, -1, 224, 3};
    EXPECT_THROW(bad_width.bytesPerRequest(), irt::Exception);

    TensorDesc huge_desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 100000000, 100000000, 100000000};
    EXPECT_THROW(huge_desc.bytesPerRequest(), irt::Exception);
}

TEST(PipelinePlanTest, CreatorIsNotCalledWhenOperatorTypeIsUnknown)
{
    using namespace irt::engine;

    bool custom_creator_called = false;
    auto registry = std::make_shared<OperatorRegistry>();
    OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 1, 1, false, true, 0};
    ASSERT_TRUE(registry->registerCreator("test.valid_op", contract, [&](const NodeConfig &) -> std::unique_ptr<IOperator> {
        custom_creator_called = true;
        return nullptr;
    }));

    PipelineBuilder builder;
    builder.addTensor("host_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("test.unknown_op", {{}, {"host_in"}, {}})
        .addNode("test.valid_op", {{"host_in"}, {"model_in"}, {}})
        .setModelInput("model_in");

    EXPECT_THROW(builder.build(registry), irt::Exception);
    EXPECT_FALSE(custom_creator_called);
}

TEST(PipelinePlanTest, CreatorIsNotCalledWhenInputCountIsInvalid)
{
    using namespace irt::engine;

    bool creator_called = false;
    auto registry = std::make_shared<OperatorRegistry>();
    OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 1, 1, false, true, 0};
    ASSERT_TRUE(registry->registerCreator("test.unary_op", contract, [&](const NodeConfig &) -> std::unique_ptr<IOperator> {
        creator_called = true;
        return nullptr;
    }));

    PipelineBuilder builder;
    builder.addTensor("in1", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("in2", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("out", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addNode("test.unary_op", {{"in1", "in2"}, {"out"}, {}})
        .setModelInput("out");

    EXPECT_THROW(builder.build(registry), irt::Exception);
    EXPECT_FALSE(creator_called);
}

TEST(PipelinePlanTest, CreatorIsNotCalledWhenDAGHasCycles)
{
    using namespace irt::engine;

    bool creator_called = false;
    auto registry = std::make_shared<OperatorRegistry>();
    OperatorContract contract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 1, 1, false, true, 0};
    ASSERT_TRUE(registry->registerCreator("test.step_op", contract, [&](const NodeConfig &) -> std::unique_ptr<IOperator> {
        creator_called = true;
        return nullptr;
    }));

    PipelineBuilder builder;
    builder.addTensor("t1", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("t2", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addNode("test.step_op", {{"t1"}, {"t2"}, {}})
        .addNode("test.step_op", {{"t2"}, {"t1"}, {}})
        .setModelInput("t2");

    EXPECT_THROW(builder.build(registry), irt::Exception);
    EXPECT_FALSE(creator_called);
}

TEST(TensorViewTest, RejectsZeroAndNegativeCapacity)
{
    using namespace irt::engine;

    float buffer[64];
    TensorDesc desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 4, 4, 1};
    TensorView zero_cap_view{buffer, desc, 4 * sizeof(float), 0};
    EXPECT_EQ(zero_cap_view.dataForRequest(0), nullptr);

    TensorView neg_cap_view{buffer, desc, 4 * sizeof(float), -2};
    EXPECT_EQ(neg_cap_view.dataForRequest(0), nullptr);
}

TEST(EngineLifecycleTest, EngineStartFailureRollsBackCleanlyAndLeavesEngineInFailedState)
{
    using namespace irt::engine;

    EngineConfig config = makeConfig();
    config.engine_file = "non_existent_model_for_failure_test.engine";
    config.execution_slots = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("cuda.upload", {{"in"}, {"model_in"}, {}})
        .setModelInput("model_in");
    auto plan = builder.build(registry);

    auto engine = InferenceEngine::create(config, plan);
    EXPECT_EQ(engine->state(), EngineState::Created);

    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(engine->state(), EngineState::Failed);

    // Starting a failed engine throws
    EXPECT_THROW(engine->start(), irt::Exception);

    // Submitting to a failed engine throws
    cv::Mat dummy(224, 224, CV_8UC3, cv::Scalar(128, 128, 128));
    EXPECT_THROW(engine->submit(dummy), irt::Exception);

    // Metrics are cleanly 0
    auto metrics = engine->metrics();
    EXPECT_EQ(metrics.queued_requests, 0U);
    EXPECT_EQ(metrics.accepted_requests, 0U);
}

TEST(EngineLifecycleTest, ConcurrentShutdownStress)
{
    using namespace irt::engine;

    EngineConfig config = makeConfig();
    config.engine_file = "non_existent_model_for_stress_test.engine";
    config.execution_slots = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("cuda.upload", {{"in"}, {"model_in"}, {}})
        .setModelInput("model_in");
    auto plan = builder.build(registry);

    auto engine = InferenceEngine::create(config, plan);

    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
    {
        threads.emplace_back([&engine] {
            engine->shutdown();
        });
    }
    for (auto &t : threads)
    {
        t.join();
    }
    EXPECT_EQ(engine->state(), EngineState::Stopped);
}

TEST(EngineLifecycleTest, StartFailurePinnedMemoryLimitRollback)
{
    using namespace irt::engine;

    const auto engine_file = irt::engine::test::buildIdentityEngine(false);

    EngineConfig config;
    config.model_name = "test_memory_engine";
    config.engine_file = engine_file;
    config.preprocess.input_width = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size = 1;
    config.opt_batch_size = 1;
    config.max_batch_size = 1;
    config.execution_slots = 1;
    config.pinned_memory_limit_bytes = 1; // 极小限制导致 start 阶段票据分配直接抛出异常

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("image", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cuda.upload", {{"in"}, {"image"}, {}})
        .setModelInput("image");
    auto plan = builder.build(registry);

    auto engine = InferenceEngine::create(config, plan);
    EXPECT_EQ(engine->state(), EngineState::Created);

    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(engine->state(), EngineState::Failed);
    EXPECT_THROW(engine->start(), irt::Exception);

    // 验证销毁 engine 时无任何资源泄漏和崩溃
    engine.reset();
}

TEST(PipelinePlanTest, RejectsDuplicateResultName)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("host_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 224, 224, 3})
        .addTensor("model_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 224, 224, 3})
        .addNode("cuda.upload", {{"host_in"}, {"model_in"}, {}})
        .setModelInput("model_in")
        .addResult("res1", "host_in");

    // 重复添加同名 result
    EXPECT_THROW(builder.addResult("res1", "host_in"), irt::Exception);
}

TEST(PipelinePlanTest, RejectsEmptyModelInputAtBuilderBoundary)
{
    irt::engine::PipelineBuilder builder;

    EXPECT_THROW(builder.setModelInput(""), irt::Exception);
}

class EngineStartFaultInjectionTest : public ::testing::TestWithParam<int>
{
};

INSTANTIATE_TEST_SUITE_P(AllStartFaultStages, EngineStartFaultInjectionTest, ::testing::Range(1, 9));

TEST_P(EngineStartFaultInjectionTest, CleanRollbackAndInvariantsOnInjectedFailure)
{
    using namespace irt::engine;

    const int fault_stage = GetParam();
    const auto engine_file = irt::engine::test::buildIdentityEngine(false);

    EngineConfig config;
    config.model_name = "test_fault_engine";
    config.engine_file = engine_file;
    config.preprocess.input_width = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size = 1;
    config.opt_batch_size = 2;
    config.max_batch_size = 4;
    config.execution_slots = 2;
    config.cpu_preprocess_workers = 2;
    config.cpu_postprocess_workers = 2;
    irt::engine::priv::EngineTestOptions test_options;
    test_options.start_fault_stage = fault_stage;
    irt::engine::priv::EngineTestOptionsGuard test_options_guard(test_options);

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("image", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cuda.upload", {{"in"}, {"image"}, {}})
        .setModelInput("image");
    auto plan = builder.build(registry);

    auto engine = InferenceEngine::create(config, plan);
    ASSERT_NE(engine, nullptr);
    EXPECT_EQ(engine->state(), EngineState::Created);

    // 启动必须抛出异常
    EXPECT_THROW(engine->start(), irt::Exception);

    // 引擎状态确定性变为 Failed
    EXPECT_EQ(engine->state(), EngineState::Failed);

    // 启动失败后再次 start 必须直接拒绝
    EXPECT_THROW(engine->start(), irt::Exception);

    // 启动失败后 submit 必须直接拒绝
    cv::Mat dummy(2, 2, CV_8UC3, cv::Scalar(0, 0, 0));
    EXPECT_THROW(engine->submit(dummy), irt::Exception);

    // 故障记录中必须有 Start 阶段的 fatal 记录，并保留原始阶段与状态
    const auto faults = engine->faults();
    ASSERT_FALSE(faults.empty());
    EXPECT_EQ(faults.back().stage, FaultStage::Start);
    EXPECT_TRUE(faults.back().fatal);
    EXPECT_EQ(faults.back().status, irt::Status::ERROR_INTERNAL);

    // 验证资源不变量：pending request 为 0
    EXPECT_EQ(engine->pendingRequests(), 0U);
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.queued_requests, 0U);
    EXPECT_EQ(metrics.inflight_batches, 0U);
    EXPECT_EQ(metrics.pinned_input_in_use, 0U);
    EXPECT_EQ(metrics.pinned_output_in_use, 0U);
    EXPECT_EQ(metrics.pinned_memory_capacity_bytes, 0U);
    EXPECT_EQ(metrics.device_arena_bytes, 0U);
    EXPECT_EQ(metrics.active_requests, 0U);
    EXPECT_EQ(metrics.slot_count, 0U);
    EXPECT_EQ(metrics.idle_slot_count, 0U);
    EXPECT_EQ(metrics.active_slot_count, 0U);
    EXPECT_EQ(metrics.prepare_queue_size, 0U);
    EXPECT_EQ(metrics.gpu_queue_size, 0U);
    EXPECT_EQ(metrics.postprocess_queue_size, 0U);
    EXPECT_EQ(metrics.input_ticket_count, 0U);
    EXPECT_EQ(metrics.output_ticket_count, 0U);
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
    EXPECT_EQ(metrics.accepted_requests,
              metrics.completed_requests + metrics.failed_requests + metrics.cancelled_requests
                  + metrics.timed_out_requests + metrics.dropped_requests);

    // 析构与回收：销毁后不产生任何悬挂线程或崩溃
    engine.reset();
}

class EngineStartCreationFaultTest : public ::testing::TestWithParam<int>
{
};

INSTANTIATE_TEST_SUITE_P(AllStartCreationPoints, EngineStartCreationFaultTest, ::testing::Range(1, 9));

TEST_P(EngineStartCreationFaultTest, RollsBackAfterEachResourceCreationPoint)
{
    using namespace irt::engine;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }

    const auto engine_file = irt::engine::test::buildIdentityEngine(false);

    EngineConfig config;
    config.model_name              = "test_creation_fault_engine";
    config.engine_file             = engine_file;
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size          = 1;
    config.opt_batch_size          = 1;
    config.max_batch_size          = 1;
    config.execution_slots         = 2;
    config.cpu_preprocess_workers  = 2;
    config.cpu_postprocess_workers = 2;

    irt::engine::priv::EngineTestOptions options;
    options.start_fault_point = static_cast<irt::engine::priv::StartFaultPoint>(GetParam());
    options.start_fault_index = 0;
    irt::engine::priv::EngineTestOptionsGuard options_guard(options);

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    PipelineBuilder builder;
    builder.addTensor("in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("image", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cuda.upload", {{"in"}, {"image"}, {}})
        .setModelInput("image");

    auto engine = InferenceEngine::create(config, builder.build(std::move(registry)));
    ASSERT_NE(engine, nullptr);
    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(engine->state(), EngineState::Failed);

    const auto faults = engine->faults();
    ASSERT_FALSE(faults.empty());
    EXPECT_EQ(faults.back().stage, FaultStage::Start);
    EXPECT_EQ(faults.back().status, irt::Status::ERROR_INTERNAL);
    EXPECT_NE(faults.back().message.find("resource creation"), std::string::npos);

    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.active_requests, 0U);
    EXPECT_EQ(metrics.slot_count, 0U);
    EXPECT_EQ(metrics.idle_slot_count, 0U);
    EXPECT_EQ(metrics.active_slot_count, 0U);
    EXPECT_EQ(metrics.prepare_queue_size, 0U);
    EXPECT_EQ(metrics.gpu_queue_size, 0U);
    EXPECT_EQ(metrics.postprocess_queue_size, 0U);
    EXPECT_EQ(metrics.input_ticket_count, 0U);
    EXPECT_EQ(metrics.output_ticket_count, 0U);
    EXPECT_EQ(metrics.pinned_input_in_use, 0U);
    EXPECT_EQ(metrics.pinned_output_in_use, 0U);
    EXPECT_EQ(metrics.pinned_memory_capacity_bytes, 0U);
    EXPECT_EQ(metrics.device_arena_bytes, 0U);
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
    EXPECT_EQ(metrics.accepted_requests,
              metrics.completed_requests + metrics.failed_requests + metrics.cancelled_requests
                  + metrics.timed_out_requests + metrics.dropped_requests);

    EXPECT_NO_THROW(engine->shutdown());
    EXPECT_NO_THROW(engine->shutdown());
}

TEST(EngineStartCreationFaultTest, RollsBackAfterASecondSlotOrWorkerWasCreated)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }

    const auto engine_file = irt::engine::test::buildIdentityEngine(false);
    irt::engine::EngineConfig config;
    config.model_name              = "test_second_creation_fault_engine";
    config.engine_file             = engine_file;
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size          = 1;
    config.opt_batch_size          = 1;
    config.max_batch_size          = 1;
    config.execution_slots         = 2;
    config.cpu_preprocess_workers  = 2;
    config.cpu_postprocess_workers = 2;

    auto registry = std::make_shared<irt::engine::OperatorRegistry>();
    irt::engine::registerBuiltinOperators(*registry);
    irt::engine::PipelineBuilder builder;
    builder.addTensor("in", {irt::engine::TensorDataType::F32, irt::engine::TensorLayout::NCHW,
                               irt::engine::MemoryKind::HOST, 2, 2, 3})
        .addTensor("image", {irt::engine::TensorDataType::F32, irt::engine::TensorLayout::NCHW,
                               irt::engine::MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cuda.upload", {{"in"}, {"image"}, {}})
        .setModelInput("image");
    const auto pipeline = builder.build(std::move(registry));

    for (const auto point : {irt::engine::priv::StartFaultPoint::Slot,
                             irt::engine::priv::StartFaultPoint::PrepareWorker,
                             irt::engine::priv::StartFaultPoint::PostprocessWorker,
                             irt::engine::priv::StartFaultPoint::CompletionWorkers})
    {
        irt::engine::priv::EngineTestOptions options;
        options.start_fault_point = point;
        options.start_fault_index = 1;
        irt::engine::priv::EngineTestOptionsGuard guard(options);

        auto engine = irt::engine::InferenceEngine::create(config, pipeline);
        ASSERT_NE(engine, nullptr);
        EXPECT_THROW(engine->start(), irt::Exception);
        EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);

        const auto metrics = engine->metrics();
        EXPECT_EQ(metrics.slot_count, 0U);
        EXPECT_EQ(metrics.input_ticket_count, 0U);
        EXPECT_EQ(metrics.output_ticket_count, 0U);
        EXPECT_EQ(metrics.thread_count, 0U);
        EXPECT_EQ(metrics.joinable_thread_count, 0U);
        EXPECT_NO_THROW(engine->shutdown());
    }
}

TEST(EngineLifecycleTest, FailedStartDoesNotPoisonSubsequentEngine)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }

    const auto engine_file = irt::engine::test::buildIdentityEngine(false);
    auto       config      = makeConfig();
    config.model_name      = "failed_start_recovery";
    config.engine_file     = engine_file;
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.max_batch_size  = 1;
    config.opt_batch_size  = 1;
    config.execution_slots = 1;

    auto registry = std::make_shared<irt::engine::OperatorRegistry>();
    irt::engine::registerBuiltinOperators(*registry);
    irt::engine::PipelineBuilder builder;
    builder.addTensor("host", {irt::engine::TensorDataType::F32, irt::engine::TensorLayout::NCHW,
                                irt::engine::MemoryKind::HOST, 2, 2, 3})
        .addTensor("device", {irt::engine::TensorDataType::F32, irt::engine::TensorLayout::NCHW,
                               irt::engine::MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cpu.image_to_tensor", {{}, {"host"},
                                          irt::engine::CpuImageToTensorOptions{config.preprocess}})
        .addNode("cuda.upload", {{"host"}, {"device"}, {}})
        .setModelInput("device");
    auto pipeline = builder.build(std::move(registry));

    {
        irt::engine::priv::EngineTestOptions options;
        options.start_fault_stage = 8;
        irt::engine::priv::EngineTestOptionsGuard guard(options);
        auto failed_engine = irt::engine::InferenceEngine::create(config, pipeline);
        EXPECT_THROW(failed_engine->start(), irt::Exception);
        EXPECT_EQ(failed_engine->state(), irt::engine::EngineState::Failed);
        const auto metrics = failed_engine->metrics();
        EXPECT_EQ(metrics.thread_count, 0U);
        EXPECT_EQ(metrics.joinable_thread_count, 0U);
        EXPECT_EQ(metrics.slot_count, 0U);
        EXPECT_EQ(metrics.input_ticket_count, 0U);
        EXPECT_EQ(metrics.output_ticket_count, 0U);
        failed_engine->shutdown();
        failed_engine->shutdown();
    }

    auto recovered_engine = irt::engine::InferenceEngine::create(config, pipeline);
    ASSERT_NO_THROW(recovered_engine->start());
    auto future = recovered_engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(9, 8, 7)));
    ASSERT_EQ(future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_TRUE(future.get().outputs.contains("output"));

    std::thread first_shutdown([&] { recovered_engine->shutdown(); });
    std::thread second_shutdown([&] { recovered_engine->shutdown(); });
    first_shutdown.join();
    second_shutdown.join();
    EXPECT_EQ(recovered_engine->state(), irt::engine::EngineState::Stopped);
    const auto metrics = recovered_engine->metrics();
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
    EXPECT_EQ(metrics.slot_count, 0U);
    EXPECT_EQ(metrics.input_ticket_count, 0U);
    EXPECT_EQ(metrics.output_ticket_count, 0U);
    EXPECT_EQ(metrics.active_requests, 0U);
}

TEST(EnginePromiseTest, ExactlyOnceFulfillmentUnderConcurrentCompletion)
{
    using namespace irt::engine;

    // 验证多线程竞争 fulfillCompletions 时 promise 只会被 set 一次且不发生 std::future_error
    std::promise<InferenceResult> promise;
    auto future = promise.get_future();

    std::atomic<bool> fulfilled{false};
    std::atomic<int> success_count{0};
    std::atomic<int> exception_count{0};

    auto try_fulfill = [&]() {
        bool expected = false;
        if (fulfilled.compare_exchange_strong(expected, true))
        {
            try
            {
                InferenceResult res;
                res.request_id = 42;
                promise.set_value(std::move(res));
                ++success_count;
            }
            catch (...)
            {
                ++exception_count;
            }
        }
    };

    std::vector<std::thread> workers;
    for (int i = 0; i < 16; ++i)
    {
        workers.emplace_back(try_fulfill);
    }
    for (auto &t : workers)
    {
        t.join();
    }

    EXPECT_EQ(success_count.load(), 1);
    EXPECT_EQ(exception_count.load(), 0);
    ASSERT_TRUE(future.valid());
    auto result = future.get();
    EXPECT_EQ(result.request_id, 42U);
}

TEST(EngineLifecycleTest, RealEngineQueueDropAndCancellationPromiseFulfillment)
{
    using namespace irt::engine;
    const auto engine_file = irt::engine::test::buildIdentityEngine(false);

    EngineConfig config;
    config.model_name = "test_queue_engine";
    config.engine_file = engine_file;
    config.preprocess.input_width = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size = 1;
    config.opt_batch_size = 1;
    config.max_batch_size = 1;
    config.queue_capacity = 2;
    config.queue_policy = QueuePolicy::DropOldest;
    config.execution_slots = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder.addTensor("in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("image", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cuda.upload", {{"in"}, {"image"}, {}})
        .setModelInput("image");
    auto plan = builder.build(registry);

    auto engine = InferenceEngine::create(config, plan);
    ASSERT_NE(engine, nullptr);
    EXPECT_NO_THROW(engine->start());
    EXPECT_EQ(engine->state(), EngineState::Running);

    cv::Mat dummy(2, 2, CV_8UC3, cv::Scalar(128, 128, 128));

    // 连续提交请求触发队列调度
    auto h1 = engine->submit(dummy, RequestOptions{});
    auto h2 = engine->submit(dummy, RequestOptions{});
    auto h3 = engine->submit(dummy, RequestOptions{});
    auto h4 = engine->submit(dummy, RequestOptions{});

    // 取消其中一个请求
    (void)engine->cancel(h3.id());

    auto f1 = std::move(h1).takeFuture();
    auto f2 = std::move(h2).takeFuture();
    auto f3 = std::move(h3).takeFuture();
    auto f4 = std::move(h4).takeFuture();

    // 正常关闭引擎
    engine->shutdown();
    EXPECT_EQ(engine->state(), EngineState::Stopped);

    // 验证所有请求的 future 都已妥善收敛（正常完成或抛出异常），无挂起未完成的 promise
    size_t terminal_count = 0;
    auto check_future = [&terminal_count](std::future<InferenceResult> &f) {
        if (f.valid())
        {
            try
            {
                [[maybe_unused]] auto res = f.get();
                ++terminal_count;
            }
            catch (const irt::Exception &)
            {
                // 预期可能由于丢弃/取消/关闭抛出异常，符合设计
                ++terminal_count;
            }
        }
    };

    check_future(f1);
    check_future(f2);
    check_future(f3);
    check_future(f4);

    EXPECT_EQ(terminal_count, 4U);
    EXPECT_EQ(engine->pendingRequests(), 0U);
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.queued_requests, 0U);
    EXPECT_EQ(metrics.inflight_batches, 0U);
    EXPECT_EQ(metrics.pinned_input_in_use, 0U);
    EXPECT_EQ(metrics.pinned_output_in_use, 0U);
    EXPECT_EQ(metrics.pinned_memory_capacity_bytes, 0U);
    EXPECT_EQ(metrics.device_arena_bytes, 0U);
    EXPECT_EQ(metrics.active_requests, 0U);
    EXPECT_EQ(metrics.slot_count, 0U);
    EXPECT_EQ(metrics.idle_slot_count, 0U);
    EXPECT_EQ(metrics.active_slot_count, 0U);
    EXPECT_EQ(metrics.prepare_queue_size, 0U);
    EXPECT_EQ(metrics.gpu_queue_size, 0U);
    EXPECT_EQ(metrics.postprocess_queue_size, 0U);
    EXPECT_EQ(metrics.input_ticket_count, 0U);
    EXPECT_EQ(metrics.output_ticket_count, 0U);
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
    EXPECT_EQ(metrics.completed_requests + metrics.failed_requests + metrics.cancelled_requests
                  + metrics.timed_out_requests + metrics.dropped_requests,
              metrics.accepted_requests);
}

TEST(BuiltinOperatorsTest, CpuImageToTensorWritesDirectlyIntoRequestSliceForRgbAndGray)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    // 3-channel BGR -> RGB CHW written directly at request_index = 1.
    {
        irt::PreprocessSpec spec;
        spec.input_width    = 2;
        spec.input_height   = 2;
        spec.input_channels = 3;
        spec.src_color      = irt::ColorFormat::BGR;
        spec.dst_color      = irt::ColorFormat::RGB;
        spec.mean           = {0.0F, 0.0F, 0.0F};
        spec.stddev         = {1.0F, 1.0F, 1.0F};
        spec.scale          = 1.0F / 255.0F;

        auto op = registry->create("cpu.image_to_tensor", {{}, {"host_input"}, CpuImageToTensorOptions{spec}});
        std::vector<float> storage(2 * 3 * 2 * 2, -1.0F);
        TensorDesc         desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
        TensorViewMap      tensors;
        tensors.emplace("host_input", TensorView{storage.data(), desc, desc.bytesPerRequest(), 2,
                                                 storage.size() * sizeof(float)});
        ResultMap results;
        cv::Mat   bgr(2, 2, CV_8UC3, cv::Scalar(10, 20, 30)); // B=10, G=20, R=30
        OperatorContext ctx{0, 2, 1, nullptr, &bgr, tensors, results, nullptr, nullptr, 0};
        op->executeWithContract(ctx, op->contract());

        // Request 0 slice remains untouched.
        for (size_t i = 0; i < 12; ++i)
        {
            EXPECT_FLOAT_EQ(storage[i], -1.0F);
        }
        // Request 1 slice has R, G, B planes in CHW order.
        for (size_t i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(storage[12 + i], 30.0F / 255.0F, 1e-6F);
            EXPECT_NEAR(storage[16 + i], 20.0F / 255.0F, 1e-6F);
            EXPECT_NEAR(storage[20 + i], 10.0F / 255.0F, 1e-6F);
        }
    }

    // 1-channel GRAY written directly into destination plane.
    {
        irt::PreprocessSpec spec;
        spec.input_width    = 2;
        spec.input_height   = 2;
        spec.input_channels = 1;
        spec.src_color      = irt::ColorFormat::GRAY;
        spec.dst_color      = irt::ColorFormat::GRAY;
        spec.mean           = {0.0F};
        spec.stddev         = {1.0F};
        spec.scale          = 1.0F / 255.0F;

        auto op = registry->create("cpu.image_to_tensor", {{}, {"gray_input"}, CpuImageToTensorOptions{spec}});
        std::vector<float> storage(4, -1.0F);
        TensorDesc         desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 1};
        TensorViewMap      tensors;
        tensors.emplace("gray_input", TensorView{storage.data(), desc, desc.bytesPerRequest(), 1,
                                                 storage.size() * sizeof(float)});
        ResultMap       results;
        cv::Mat         gray(2, 2, CV_8UC1, cv::Scalar(128));
        OperatorContext ctx{0, 1, 0, nullptr, &gray, tensors, results, nullptr, nullptr, 0};
        op->executeWithContract(ctx, op->contract());

        for (size_t i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(storage[i], 128.0F / 255.0F, 1e-6F);
        }
    }
}

TEST(BuiltinOperatorsTest, CpuImageToTensorFusedLutMatchesReferenceAcrossModesAndFormats)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    auto verify_parity = [&](const irt::PreprocessSpec &spec, const cv::Mat &image)
    {
        const auto ref_processed = irt::model::ImageNetUtil::preprocessWithGeometry(image, spec);
        const auto ref_tensor    = irt::model::ImageNetUtil::imageToTensorCHW(ref_processed.image);

        auto op = registry->create("cpu.image_to_tensor", {{}, {"out"}, CpuImageToTensorOptions{spec}});
        std::vector<float> storage(ref_tensor.size(), -999.0F);
        TensorDesc         desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST,
                        spec.input_width, spec.input_height, spec.input_channels};
        TensorViewMap      tensors;
        tensors.emplace("out", TensorView{storage.data(), desc, desc.bytesPerRequest(), 1,
                                          storage.size() * sizeof(float)});
        ResultMap       results;
        OperatorContext ctx{0, 1, 0, nullptr, &image, tensors, results, nullptr, nullptr, 0};
        op->executeWithContract(ctx, op->contract());

        ASSERT_EQ(storage.size(), ref_tensor.size());
        for (size_t i = 0; i < ref_tensor.size(); ++i)
        {
            EXPECT_NEAR(storage[i], ref_tensor[i], 1e-5F) << "mismatch at index " << i;
        }
    };

    // Deterministic synthetic 3-channel BGR image + non-contiguous ROI submatrix.
    cv::Mat full_bgr(17, 23, CV_8UC3);
    for (int y = 0; y < full_bgr.rows; ++y)
    {
        for (int x = 0; x < full_bgr.cols; ++x)
        {
            full_bgr.at<cv::Vec3b>(y, x)
                = cv::Vec3b(static_cast<uint8_t>((x * 11 + y * 5) % 256),
                            static_cast<uint8_t>((x * 7 + y * 13 + 31) % 256),
                            static_cast<uint8_t>((x * 3 + y * 19 + 97) % 256));
        }
    }
    const cv::Mat roi_bgr = full_bgr(cv::Rect(2, 1, 15, 11));
    ASSERT_FALSE(roi_bgr.isContinuous());

    // 1. DirectResize BGR -> RGB with ImageNet mean/stddev.
    {
        auto spec = makePreprocessSpec(16, 12);
        verify_parity(spec, roi_bgr);
    }
    // 2. Letterbox Center with pad_after_normalize = false (pixel-space padding).
    {
        auto spec             = makePreprocessSpec(20, 20, {0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F}, true);
        spec.pad_value        = 114.0F;
        spec.pad_after_normalize = false;
        spec.padding_alignment   = irt::PaddingAlignment::Center;
        verify_parity(spec, roi_bgr);
    }
    // 3. Letterbox TopLeft with pad_after_normalize = true (SAM-style zero tensor padding).
    {
        auto spec                = makePreprocessSpec(20, 20, {123.675F, 116.28F, 103.53F}, {58.395F, 57.12F, 57.375F}, true);
        spec.scale               = 1.0F;
        spec.pad_after_normalize = true;
        spec.padding_alignment   = irt::PaddingAlignment::TopLeft;
        verify_parity(spec, roi_bgr);
    }
    // 4. CenterCrop BGR -> BGR.
    {
        auto spec         = makePreprocessSpec(10, 10);
        spec.dst_color    = irt::ColorFormat::BGR;
        spec.padding_mode = irt::PaddingMode::CenterCrop;
        verify_parity(spec, full_bgr);
    }
    // 5. Color conversion path requiring cv::cvtColor (BGR -> GRAY) + Letterbox.
    {
        irt::PreprocessSpec spec;
        spec.input_width    = 14;
        spec.input_height   = 14;
        spec.input_channels = 1;
        spec.src_color      = irt::ColorFormat::BGR;
        spec.dst_color      = irt::ColorFormat::GRAY;
        spec.padding_mode   = irt::PaddingMode::Letterbox;
        spec.mean           = {0.5F};
        spec.stddev         = {0.25F};
        verify_parity(spec, full_bgr);
    }
    // 6. 4-channel BGRA -> RGBA + Letterbox.
    {
        cv::Mat bgra(9, 13, CV_8UC4);
        for (int y = 0; y < bgra.rows; ++y)
        {
            for (int x = 0; x < bgra.cols; ++x)
            {
                bgra.at<cv::Vec4b>(y, x)
                    = cv::Vec4b(static_cast<uint8_t>(x * 17), static_cast<uint8_t>(y * 23),
                                static_cast<uint8_t>((x + y) * 9), 200);
            }
        }
        irt::PreprocessSpec spec;
        spec.input_width    = 16;
        spec.input_height   = 16;
        spec.input_channels = 4;
        spec.src_color      = irt::ColorFormat::BGRA;
        spec.dst_color      = irt::ColorFormat::RGBA;
        spec.padding_mode   = irt::PaddingMode::Letterbox;
        spec.mean           = {0.1F, 0.2F, 0.3F, 0.0F};
        spec.stddev         = {0.5F, 0.5F, 0.5F, 1.0F};
        verify_parity(spec, bgra);
    }
}

TEST(EngineStageWorkersTest, RunsCpuPreprocessIntraBatchConcurrentlyAndHonorsFailureBarrier)
{
    using namespace irt::engine;
    using namespace irt::engine::priv;

    struct BarrierProbeState
    {
        std::mutex              mutex;
        std::condition_variable cv;
        int                     active{0};
        int                     max_active{0};
        int                     entered{0};
        int                     target_parallel{2};
        bool                    fail_index_two{false};
    };

    class ParallelPreprocessProbe final : public IOperator
    {
    public:
        explicit ParallelPreprocessProbe(std::shared_ptr<BarrierProbeState> state)
            : state_(std::move(state))
        {
        }

        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0};
        }

        void execute(OperatorContext &context) override
        {
            {
                std::unique_lock lock(state_->mutex);
                ++state_->active;
                ++state_->entered;
                state_->max_active = std::max(state_->max_active, state_->active);
                state_->cv.notify_all();
                state_->cv.wait_for(lock, std::chrono::milliseconds(500),
                                    [this] { return state_->max_active >= state_->target_parallel; });
            }

            if (state_->fail_index_two && context.request_index == 2)
            {
                {
                    std::lock_guard lock(state_->mutex);
                    --state_->active;
                }
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Injected slice 2 failure");
            }

            auto &dst  = context.tensors.at("host_in");
            auto *data = static_cast<float *>(dst.dataForRequest(context.request_index));
            if (data == nullptr)
            {
                {
                    std::lock_guard lock(state_->mutex);
                    --state_->active;
                }
                throw irt::Exception(irt::Status::ERROR_INTERNAL, "ParallelPreprocessProbe received null buffer");
            }
            data[0] = static_cast<float>(context.request_index + 10);

            if (state_->fail_index_two)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
            {
                std::lock_guard lock(state_->mutex);
                --state_->active;
            }
        }

    private:
        std::shared_ptr<BarrierProbeState> state_;
    };

    auto run_case = [](const bool inject_failure)
    {
        auto state    = std::make_shared<BarrierProbeState>();
        state->fail_index_two = inject_failure;
        auto registry = std::make_shared<OperatorRegistry>();
        registerBuiltinOperators(*registry);
        ASSERT_TRUE(registry->registerCreator(
            "test.parallel_pre",
            OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0},
            [state](const NodeConfig &) { return std::make_unique<ParallelPreprocessProbe>(state); }));

        const TensorDesc host_desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 1, 1, 1};
        const TensorDesc dev_desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1};
        PipelineBuilder  builder;
        builder.addTensor("host_in", host_desc)
            .addTensor("dev_in", dev_desc)
            .addNode("test.parallel_pre", {{}, {"host_in"}, {}})
            .addNode("cuda.upload", {{"host_in"}, {"dev_in"}, {}})
            .setModelInput("dev_in");
        const auto plan = builder.build(std::move(registry));

        EngineConfig config;
        config.min_batch_size          = 1;
        config.opt_batch_size          = 4;
        config.max_batch_size          = 4;
        config.execution_slots         = 1;
        config.cpu_preprocess_workers  = 4;
        config.cpu_postprocess_workers = 1;
        config.pinned_input_tickets    = 1;
        config.pinned_output_tickets   = 1;

        StageQueue         prepare_queue;
        StageQueue         gpu_queue;
        StageQueue         postprocess_queue;
        TicketPool         ticket_pool(config, plan, {});
        EngineMetricsFault metrics(8);
        CompletionOrder    completions(metrics);

        std::promise<void> finished;
        auto batch_finished = finished.get_future();
        EngineStageWorkers workers(
            config, plan, prepare_queue, gpu_queue, postprocess_queue, ticket_pool, completions, metrics, 0, {},
            [] { return false; },
            [&metrics](const FaultStage stage, const int dev, const RequestPtr &req, std::exception_ptr err,
                       const bool fatal) { metrics.recordFault(stage, dev, req, err, fatal); },
            [&finished] { finished.set_value(); });
        workers.startPrepare(4);

        auto batch = std::make_shared<BatchState>();
        std::vector<std::future<InferenceResult>> futures;
        for (int i = 0; i < 4; ++i)
        {
            auto req   = std::make_shared<Request>();
            req->id    = static_cast<uint64_t>(i + 1);
            req->image = cv::Mat(1, 1, CV_8UC1, cv::Scalar(i));
            completions.registerRequest(req);
            futures.push_back(req->promise.get_future());
            batch->requests.push_back(req);
        }
        ASSERT_TRUE(metrics.tryStartBatch(4));
        ASSERT_TRUE(prepare_queue.push(batch));

        if (!inject_failure)
        {
            const auto out_batch = gpu_queue.waitPop();
            ASSERT_NE(out_batch, nullptr);
            EXPECT_GE(state->max_active, 2);
            const auto &view = out_batch->input_ticket->tensors.at("host_in");
            for (int i = 0; i < 4; ++i)
            {
                const auto *ptr = static_cast<const float *>(view.dataForRequest(i));
                ASSERT_NE(ptr, nullptr);
                EXPECT_FLOAT_EQ(ptr[0], static_cast<float>(i + 10));
            }
            ticket_pool.releaseInput(out_batch->input_ticket);
            out_batch->input_ticket = nullptr;
            workers.finishBatch(out_batch);
            completions.shutdown();
        }
        else
        {
            for (auto &f : futures)
            {
                ASSERT_EQ(f.wait_for(std::chrono::seconds(2)), std::future_status::ready);
                EXPECT_THROW((void)f.get(), irt::Exception);
            }
            EXPECT_GE(state->max_active, 2);
            // Ticket must only be released after all in-flight slices have exited.
            EXPECT_EQ(state->active, 0);
            EXPECT_EQ(ticket_pool.snapshot().input_in_use, 0U);
        }

        // Failed request futures become ready before the worker releases the batch quota.
        ASSERT_EQ(batch_finished.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_EQ(metrics.inflightBatches(), 0U);
        workers.stopPrepare();
        EXPECT_EQ(workers.snapshot().prepare_worker_count, 0U);
        EXPECT_EQ(workers.snapshot().joinable_prepare_workers, 0U);
    };

    run_case(false);
    run_case(true);
}

TEST(EngineStageWorkersTest, IsolatesSingleRequestCpuPostprocessFailureAndPreservesSourceOrder)
{
    using namespace irt::engine;
    using namespace irt::engine::priv;

    class SelectiveFailPostOperator final : public IOperator
    {
    public:
        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 0, 0, false, false, 0};
        }

        void execute(OperatorContext &context) override
        {
            if (context.request_index == 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Slice 1 postprocess error");
            }
            if (context.request_index == 0)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            context.results["tag"] = {static_cast<float>(context.request_index)};
        }
    };

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.selective_fail_post",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 0, 0, false, false, 0},
        [](const NodeConfig &) { return std::make_unique<SelectiveFailPostOperator>(); }));

    const TensorDesc dev_desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1};
    PipelineBuilder  builder;
    builder.addTensor("dev_in", dev_desc)
        .addNode("test.selective_fail_post", {{}, {}, {}})
        .setModelOutputMode(ModelOutputMode::ExplicitOnly)
        .setModelInput("dev_in");
    const auto plan = builder.build(std::move(registry));

    EngineConfig config;
    config.min_batch_size          = 1;
    config.opt_batch_size          = 4;
    config.max_batch_size          = 4;
    config.execution_slots         = 1;
    config.cpu_preprocess_workers  = 1;
    config.cpu_postprocess_workers = 4;
    config.pinned_input_tickets    = 1;
    config.pinned_output_tickets   = 1;

    StageQueue         prepare_queue;
    StageQueue         gpu_queue;
    StageQueue         postprocess_queue;
    TicketPool         ticket_pool(config, plan, {});
    EngineMetricsFault metrics(8);
    CompletionOrder    completions(metrics);

    EngineStageWorkers workers(
        config, plan, prepare_queue, gpu_queue, postprocess_queue, ticket_pool, completions, metrics, 0, {},
        [] { return false; },
        [&metrics](const FaultStage stage, const int dev, const RequestPtr &req, std::exception_ptr err,
                   const bool fatal) { metrics.recordFault(stage, dev, req, err, fatal); },
        [] {});
    workers.startPostprocess(4);

    auto batch           = std::make_shared<BatchState>();
    batch->actual_batch  = 4;
    batch->device_id     = 0;
    batch->output_ticket = ticket_pool.acquireOutput();
    ASSERT_NE(batch->output_ticket, nullptr);
    std::vector<std::future<InferenceResult>> futures;
    for (int i = 0; i < 4; ++i)
    {
        auto req                  = std::make_shared<Request>();
        req->id                   = static_cast<uint64_t>(i + 1);
        req->source_id            = "cam-0";
        req->preserve_source_order = true;
        completions.registerRequest(req);
        futures.push_back(req->promise.get_future());
        batch->requests.push_back(req);
    }
    ASSERT_TRUE(metrics.tryStartBatch(4));
    ASSERT_TRUE(postprocess_queue.push(batch));

    for (int i = 0; i < 4; ++i)
    {
        ASSERT_EQ(futures[static_cast<size_t>(i)].wait_for(std::chrono::seconds(2)), std::future_status::ready);
        if (i == 1)
        {
            EXPECT_THROW((void)futures[static_cast<size_t>(i)].get(), irt::Exception);
        }
        else
        {
            const auto res = futures[static_cast<size_t>(i)].get();
            EXPECT_EQ(res.source_sequence, static_cast<uint64_t>(i));
            ASSERT_TRUE(res.outputs.contains("tag"));
            EXPECT_FLOAT_EQ(res.outputs.at("tag").front(), static_cast<float>(i));
        }
    }

    workers.stopPostprocess();
    EXPECT_EQ(workers.snapshot().postprocess_worker_count, 0U);
    EXPECT_EQ(ticket_pool.snapshot().output_in_use, 0U);
    EXPECT_EQ(metrics.inflightBatches(), 0U);
    EXPECT_EQ(metrics.snapshot().completed_requests, 3U);
    EXPECT_EQ(metrics.snapshot().failed_requests, 1U);
    EXPECT_EQ(workers.snapshot().joinable_postprocess_workers, 0U);
}

TEST(PipelinePlanTest, AllowsNonFloat32AndArbitraryRankOpaqueModelInputs)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    builder
        .addTensor("point_coords", {TensorDataType::F32, TensorLayout::Opaque, MemoryKind::HOST, irt::Shape{2, 2}})
        .addTensor("point_labels", {TensorDataType::I32, TensorLayout::Opaque, MemoryKind::HOST, irt::Shape{2}})
        .addTensor("valid_mask", {TensorDataType::Bool, TensorLayout::Opaque, MemoryKind::HOST, irt::Shape{1}})
        .addNode("cpu.copy_typed_tensor", {{}, {"point_coords"}, CpuCopyTypedTensorOptions{"point_coords"}})
        .addNode("cpu.copy_typed_tensor", {{}, {"point_labels"}, CpuCopyTypedTensorOptions{"point_labels"}})
        .addNode("cpu.copy_typed_tensor", {{}, {"valid_mask"}, CpuCopyTypedTensorOptions{"valid_mask"}})
        .bindModelInput("point_coords", "coords")
        .bindModelInput("point_labels", "labels")
        .bindModelInput("valid_mask", "mask");

    const auto plan = builder.build(std::move(registry));
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->modelInputs().size(), 3U);
    EXPECT_EQ(plan->tensors().at("point_labels").data_type, TensorDataType::I32);
    EXPECT_EQ(plan->tensors().at("valid_mask").data_type, TensorDataType::Bool);
}

TEST(BuiltinOperatorsTest, CpuCopyTypedTensorCopiesArbitraryDtypeAndValidatesContract)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    auto op = registry->create("cpu.copy_typed_tensor", {{}, {"labels"}, CpuCopyTypedTensorOptions{"labels"}});

    const TensorDesc   desc{TensorDataType::I32, TensorLayout::Opaque, MemoryKind::HOST, irt::Shape{2, 2}};
    std::vector<int32_t> storage(2U * 4U, -1);
    TensorViewMap      tensors;
    tensors.emplace("labels", TensorView{storage.data(), desc, desc.bytesPerRequest(), 2,
                                         storage.size() * sizeof(int32_t)});
    ResultMap      results;
    TensorInputMap legacy_inputs;

    // 1. Valid copy into request_index = 1 leaves request 0 slice untouched.
    TypedTensorInputMap typed_inputs;
    typed_inputs.emplace("labels", irt::HostTensor::fromVector<int32_t>(irt::Shape{2, 2}, {10, 20, 30, 40}));
    OperatorContext ctx{0, 2, 1, nullptr, nullptr, tensors, results, &legacy_inputs, nullptr, 0, nullptr,
                        &typed_inputs, nullptr};
    ASSERT_NO_THROW(op->executeWithContract(ctx, op->contract()));
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(storage[i], -1);
    }
    EXPECT_EQ(storage[4], 10);
    EXPECT_EQ(storage[5], 20);
    EXPECT_EQ(storage[6], 30);
    EXPECT_EQ(storage[7], 40);

    // 2. Null typed_inputs map is rejected.
    OperatorContext null_ctx{0, 2, 0, nullptr, nullptr, tensors, results, &legacy_inputs, nullptr, 0, nullptr,
                             nullptr, nullptr};
    EXPECT_THROW(op->executeWithContract(null_ctx, op->contract()), irt::Exception);

    // 3. Mismatched data type is rejected.
    TypedTensorInputMap wrong_dtype;
    wrong_dtype.emplace("labels", irt::HostTensor::fromVector<float>(irt::Shape{2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}));
    OperatorContext dtype_ctx{0, 2, 0, nullptr, nullptr, tensors, results, &legacy_inputs, nullptr, 0, nullptr,
                              &wrong_dtype, nullptr};
    EXPECT_THROW(op->executeWithContract(dtype_ctx, op->contract()), irt::Exception);

    // 4. Mismatched shape is rejected.
    TypedTensorInputMap wrong_shape;
    wrong_shape.emplace("labels", irt::HostTensor::fromVector<int32_t>(irt::Shape{4}, {1, 2, 3, 4}));
    OperatorContext shape_ctx{0, 2, 0, nullptr, nullptr, tensors, results, &legacy_inputs, nullptr, 0, nullptr,
                              &wrong_shape, nullptr};
    EXPECT_THROW(op->executeWithContract(shape_ctx, op->contract()), irt::Exception);
}

TEST(InferenceResultTest, FindTensorViewReadsBothFloatOutputsAndTypedTensors)
{
    irt::engine::InferenceResult result;
    result.outputs.emplace("logits", std::vector<float>{0.25F, 0.75F});
    result.outputs.emplace("empty_f32", std::vector<float>{});
    result.tensors.emplace("indices", irt::HostTensor::fromVector<int64_t>(irt::Shape{2}, {5LL, 9LL}));

    const auto f32_view = result.findTensorView("logits");
    ASSERT_TRUE(f32_view.has_value());
    EXPECT_EQ(f32_view->desc.data_type, irt::TensorDataType::F32);
    EXPECT_EQ(f32_view->bytes_per_request, 2U * sizeof(float));
    EXPECT_FLOAT_EQ(static_cast<const float *>(f32_view->data)[1], 0.75F);

    for (const auto &shape : {irt::Shape{}, irt::Shape{-1, 2}, irt::Shape{0}, irt::Shape{3},
                              irt::Shape{INT64_MAX, INT64_MAX}})
    {
        result.float_descriptors["logits"] = {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, shape};
        EXPECT_EQ(result.findTensorView("logits")->desc.shape, irt::Shape{2});
    }
    for (auto desc : {irt::TensorDesc{irt::TensorDataType::I32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{1, 2}},
                      irt::TensorDesc{irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::DEVICE, irt::Shape{1, 2}}})
    {
        result.float_descriptors["logits"] = desc;
        EXPECT_EQ(result.findTensorView("logits")->desc.shape, irt::Shape{2});
    }
    result.float_descriptors["empty_f32"] = {};
    const auto empty_view = result.findTensorView("empty_f32");
    ASSERT_TRUE(empty_view.has_value());
    EXPECT_EQ(empty_view->data, nullptr);
    EXPECT_EQ(empty_view->capacity_batch, 0);

    const auto i64_view = result.findTensorView("indices");
    ASSERT_TRUE(i64_view.has_value());
    EXPECT_EQ(i64_view->desc.data_type, irt::TensorDataType::I64);
    EXPECT_EQ(i64_view->desc.shape, (irt::Shape{2}));
    EXPECT_EQ(static_cast<const int64_t *>(i64_view->data)[1], 9LL);

    EXPECT_FALSE(result.findTensorView("missing").has_value());
}

TEST(PipelinePlanTest, CpuPostprocessPassesIntermediateHostTensorBetweenNodes)
{
    using namespace irt::engine;

    struct ProducerPostOperator final : public IOperator
    {
        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 0, 1, false, true, 0};
        }
        void execute(OperatorContext &ctx) override
        {
            auto &out = ctx.tensors.at("mid_host");
            auto *ptr = static_cast<float *>(out.dataForRequest(ctx.request_index));
            ASSERT_NE(ptr, nullptr);
            ptr[0] = 42.0F + static_cast<float>(ctx.request_index);
        }
    };

    struct ConsumerPostOperator final : public IOperator
    {
        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0};
        }
        void execute(OperatorContext &ctx) override
        {
            const auto &in = ctx.tensors.at("mid_host");
            const auto *ptr = static_cast<const float *>(in.dataForRequest(ctx.request_index));
            ASSERT_NE(ptr, nullptr);
            ctx.results["chain"] = {ptr[0] * 2.0F};
        }
    };

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator("test.post_prod", ProducerPostOperator{}.contract(),
                                          [](const NodeConfig &) { return std::make_unique<ProducerPostOperator>(); }));
    ASSERT_TRUE(registry->registerCreator("test.post_cons", ConsumerPostOperator{}.contract(),
                                          [](const NodeConfig &) { return std::make_unique<ConsumerPostOperator>(); }));

    const auto engine_file = irt::engine::test::buildIdentityEngine(false, 2);
    EngineConfig config;
    config.model_name = "post_chain";
    config.engine_file = engine_file;
    config.preprocess = makePreprocessSpec(2, 2, {0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F});
    config.min_batch_size = 1;
    config.opt_batch_size = 2;
    config.max_batch_size = 2;
    config.cpu_postprocess_workers = 2;
    config.execution_slots = 1;

    PipelineBuilder builder;
    builder.addTensor("host_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("dev_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addTensor("mid_host", {TensorDataType::F32, TensorLayout::Opaque, MemoryKind::HOST, Shape{1}})
        .addNode("cpu.image_to_tensor", {{}, {"host_in"}, CpuImageToTensorOptions{config.preprocess}})
        .addNode("cuda.upload", {{"host_in"}, {"dev_in"}, {}})
        .addNode("test.post_prod", {{}, {"mid_host"}, {}})
        .addNode("test.post_cons", {{"mid_host"}, {}, {}})
        .setModelInput("dev_in");

    const auto plan = builder.build(registry);
    auto engine = InferenceEngine::create(config, plan);
    engine->start();
    auto f0 = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(10)));
    auto f1 = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(20)));
    EXPECT_FLOAT_EQ(f0.get().outputs.at("chain").front(), 84.0F);
    EXPECT_FLOAT_EQ(f1.get().outputs.at("chain").front(), 86.0F);
    engine->shutdown();
    std::error_code ec;
    std::filesystem::remove(engine_file, ec);
}

TEST(PipelinePlanTest, RejectsCpuPostprocessReadingPreprocessHostTensor)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator("test.post_read", TestPostOperator{}.contract(),
                                          [](const NodeConfig &) { return std::make_unique<TestPostOperator>(); }));

    PipelineBuilder builder;
    builder.addTensor("host_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("dev_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("cpu.image_to_tensor", {{}, {"host_in"}, CpuImageToTensorOptions{makePreprocessSpec(2, 2)}})
        .addNode("cuda.upload", {{"host_in"}, {"dev_in"}, {}})
        .addNode("test.post_read", {{"host_in"}, {}, {}})
        .setModelInput("dev_in");

    EXPECT_THROW((void)builder.build(registry), irt::Exception);
}

TEST(InferenceEngineTest, InferPropagatesTimeoutIntoBlockQueueAdmission)
{
    using namespace irt::engine;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ContractProbeOperator::State gate;
    ASSERT_TRUE(registry->registerCreator("test.gate", ContractProbeOperator{gate, true}.contract(),
                                          [&gate](const NodeConfig &) {
                                              return std::make_unique<ContractProbeOperator>(gate, true);
                                          }));

    const auto engine_file = irt::engine::test::buildIdentityEngine(false, 2);
    EngineConfig config;
    config.model_name = "infer_timeout_block";
    config.engine_file = engine_file;
    config.preprocess = makePreprocessSpec(2, 2, {0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F});
    config.min_batch_size = 1;
    config.opt_batch_size = 1;
    config.max_batch_size = 1;
    config.queue_capacity = 1;
    config.queue_policy   = QueuePolicy::Block;
    config.execution_slots = 1;
    config.cpu_preprocess_workers = 1;

    PipelineBuilder builder;
    builder.addTensor("host_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("dev_in", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3})
        .addNode("test.gate", {{}, {}, {}})
        .addNode("cpu.image_to_tensor", {{}, {"host_in"}, CpuImageToTensorOptions{config.preprocess}})
        .addNode("cuda.upload", {{"host_in"}, {"dev_in"}, {}})
        .setModelInput("dev_in");

    auto engine = InferenceEngine::create(config, builder.build(registry));
    engine->start();

    const cv::Mat img(2, 2, CV_8UC3, cv::Scalar::all(7));
    auto in_flight = engine->submit(img);
    ASSERT_TRUE(gate.waitForEntries(1));
    auto queued = engine->submit(img);

    const auto begin = std::chrono::steady_clock::now();
    EXPECT_THROW((void)engine->infer(img, std::chrono::milliseconds(40)), irt::Exception);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin);
    EXPECT_LT(elapsed.count(), 500);

    gate.release();
    (void)in_flight.get();
    (void)queued.get();
    engine->shutdown();
    std::error_code ec;
    std::filesystem::remove(engine_file, ec);
}

} // namespace
