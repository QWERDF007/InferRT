#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/InferenceEngine.hpp>
#include <inferrt/model/Utils.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/BackendRuntime.hpp>
#include <inferrt/model/IModelConfig.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "TestEngineHelpers.hpp"
#include "../../src/engine/priv/EngineTestHooks.hpp"

namespace {

class DelayPostOperator final : public irt::engine::IOperator
{
public:
    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0};
    }

    void execute(irt::engine::OperatorContext &context) override
    {
        if (context.image != nullptr && context.image->data[0] == 1)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
};

class CopyFirstFloatCudaPostOperator final : public irt::engine::IOperator
{
public:
    explicit CopyFirstFloatCudaPostOperator(std::string input_name, std::string output_name)
        : input_(std::move(input_name))
        , output_(std::move(output_name))
    {
    }

    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CUDA, irt::engine::PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0};
    }

    void execute(irt::engine::OperatorContext &context) override
    {
        const auto &src = context.tensors.at(input_);
        auto       &dst = context.tensors.at(output_);
        const auto  err = cudaMemcpyAsync(dst.dataForRequest(context.request_index),
                                          src.dataForRequest(context.request_index), sizeof(float),
                                          cudaMemcpyDeviceToDevice, context.stream);
        if (err != cudaSuccess)
        {
            throw irt::Exception(irt::Status::ERROR_DEVICE, "CopyFirstFloatCudaPostOperator memcpy failed");
        }
    }

private:
    std::string input_;
    std::string output_;
};

class SummarizeTensorCpuPostOperator final : public irt::engine::IOperator
{
public:
    explicit SummarizeTensorCpuPostOperator(std::string input_name, std::string result_key)
        : input_(std::move(input_name))
        , result_key_(std::move(result_key))
    {
    }

    irt::engine::OperatorContract contract() const override
    {
        return {irt::engine::ExecutionKind::CPU, irt::engine::PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0};
    }

    void execute(irt::engine::OperatorContext &context) override
    {
        const auto &src  = context.tensors.at(input_);
        const auto *data = static_cast<const float *>(src.dataForRequest(context.request_index));
        if (data == nullptr)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "SummarizeTensorCpuPostOperator received null buffer");
        }
        context.results[result_key_] = {data[0]};
    }

private:
    std::string input_;
    std::string result_key_;
};

using irt::engine::test::buildIdentityEngine;

irt::engine::EngineConfig makeGpuConfig(const std::filesystem::path &engine_file)
{
    irt::engine::EngineConfig config;
    config.model_name              = "engine_gpu_test";
    config.engine_file             = engine_file;
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size          = 1;
    config.opt_batch_size          = 2;
    config.max_batch_size          = 4;
    config.max_wait                = std::chrono::microseconds(1000);
    config.execution_slots         = 2;
    config.cpu_preprocess_workers  = 2;
    config.cpu_postprocess_workers = 2;
    return config;
}

std::shared_ptr<const irt::engine::PipelinePlan> makePipeline(const bool two_inputs,
                                                              const bool delay_postprocess = false)
{
    using namespace irt::engine;
    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    if (delay_postprocess)
    {
        if (!registry->registerCreator("test.delay_post",
                                       DelayPostOperator{}.contract(),
                                       [](const NodeConfig &) { return std::make_unique<DelayPostOperator>(); }))
        {
            throw std::runtime_error("Failed to register delayed test operator");
        }
    }
    const TensorDesc host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    PipelineBuilder  builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addNode("cpu.image_to_tensor",
                 {
                     {},
                     {"image_host"},
                     CpuImageToTensorOptions{[]
                                             {
                                                 irt::PreprocessSpec spec;
                                                 spec.input_width    = 2;
                                                 spec.input_height   = 2;
                                                 spec.input_channels = 3;
                                                 spec.mean           = {0.0F, 0.0F, 0.0F};
                                                 spec.stddev         = {1.0F, 1.0F, 1.0F};
                                                 return spec;
                                             }()}
    })
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .bindModelInput("image_device", "image");
    if (two_inputs)
    {
        builder.addTensor("aux_host", host)
            .addTensor("aux_device", device)
            .addNode("cpu.copy_tensor", {{}, {"aux_host"}, CpuCopyTensorOptions{"aux"}})
            .addNode("cuda.upload", {{"aux_host"}, {"aux_device"}, {}})
            .bindModelInput("aux_device", "aux");
    }
    if (delay_postprocess)
    {
        builder.addNode("test.delay_post", {{"model.output"}, {}, {}});
    }
    return builder.build(std::move(registry));
}

bool hasCudaGpu()
{
    int        count  = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0)
    {
        return false;
    }
    return true;
}

TEST(InferenceEngineGpuTest, DynamicBatchMapsEveryResultToItsSourceSequence)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(false);
    auto       engine      = irt::engine::InferenceEngine::create(makeGpuConfig(engine_file), makePipeline(false));
    engine->start();

    std::vector<std::future<irt::engine::InferenceResult>> futures;
    for (int index = 0; index < 4; ++index)
    {
        cv::Mat                     image(2, 2, CV_8UC3, cv::Scalar(index, index + 1, index + 2));
        irt::engine::RequestOptions options;
        options.source_id = "camera-a";
        futures.push_back(engine->submit(image, options).takeFuture());
    }
    for (int index = 0; index < 4; ++index)
    {
        const auto result = futures[static_cast<size_t>(index)].get();
        EXPECT_EQ(result.source_id, "camera-a");
        EXPECT_EQ(result.source_sequence, static_cast<uint64_t>(index));
        ASSERT_TRUE(result.outputs.contains("output"));
        EXPECT_FLOAT_EQ(result.outputs.at("output").front(), static_cast<float>(index + 2) / 255.0F);
    }
    EXPECT_TRUE(engine->faults().empty());
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, ExternalInputOwnerReleasesBeforeCpuPostprocessFinishes)
{
    using namespace irt::engine;
    if (!hasCudaGpu()) GTEST_SKIP() << "CUDA GPU is unavailable";
    struct Gate
    {
        std::promise<bool> entered;
        std::promise<void> release;
    };
    class Observe final : public IOperator
    {
    public:
        explicit Observe(std::shared_ptr<Gate> gate) : gate_(std::move(gate)) {}
        OperatorContract contract() const override { return {ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0}; }
        void execute(OperatorContext &ctx) override
        {
            gate_->entered.set_value(ctx.image == nullptr);
            gate_->release.get_future().wait_for(std::chrono::seconds(10));
        }
    private:
        std::shared_ptr<Gate> gate_;
    };
    auto gate = std::make_shared<Gate>();
    auto entered = gate->entered.get_future();
    auto registry = std::make_shared<OperatorRegistry>();
    ASSERT_TRUE(registry->registerCreator("test.observe", Observe(gate).contract(),
        [gate](const NodeConfig &) { return std::make_unique<Observe>(gate); }));
    TensorDesc desc{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    auto plan = PipelineBuilder{}.addTensor("prepared", desc).bindModelInput("prepared", "image")
        .addNode("test.observe", {{"model.output"}, {}, {}}).build(registry);
    auto engine = InferenceEngine::create(makeGpuConfig(buildIdentityEngine(false)), plan);
    engine->start();
    auto device = std::make_shared<irt::model::DeviceBuffer>(12);
    ASSERT_EQ(cudaMemset(device->data(), 0, desc.byteSize()), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::weak_ptr<const void> probe = device;
    ExternalInputs inputs{{"prepared", {{device->data(), desc, desc.byteSize(), 1}, device, nullptr, 0}}};
    device.reset();
    auto result = engine->submit(std::move(inputs)).takeFuture();
    const auto status = entered.wait_for(std::chrono::seconds(5));
    if (status == std::future_status::ready)
    {
        EXPECT_TRUE(entered.get());
        EXPECT_TRUE(probe.expired());
    }
    gate->release.set_value();
    ASSERT_EQ(status, std::future_status::ready);
    EXPECT_EQ(result.get().outputs.at("output"), std::vector<float>(12, 0.F));
}

TEST(InferenceEngineGpuTest, PureAndMixedPinnedBatchesPreserveEveryInputOnCudaImagePipeline)
{
    using namespace irt::engine;
    if (!hasCudaGpu()) GTEST_SKIP() << "CUDA GPU is unavailable";
    auto config = makeGpuConfig(buildIdentityEngine(false));
    config.max_batch_size = config.opt_batch_size = 2;
    config.max_wait = std::chrono::seconds(1);
    config.preprocess.backend = irt::PreprocessBackend::CUDA;
    config.preprocess.padding_mode = irt::PaddingMode::DirectResize;
    config.preprocess.max_source_width = config.preprocess.max_source_height = 8;
    config.preprocess.mean = {0.F, 0.F, 0.F};
    config.preprocess.stddev = {1.F, 1.F, 1.F};
    auto plan = makeImagePipeline(config.preprocessSpec());
    const auto name = plan->modelInputs().front().tensor_name;
    auto desc = plan->tensors().at(name);
    desc.memory_kind = MemoryKind::PINNED_HOST;
    auto engine = InferenceEngine::create(config, plan);
    engine->start();
    auto submit_pinned = [&](float base) {
        auto pinned = std::make_shared<irt::model::PinnedHostBuffer>(12);
        auto *values = static_cast<float *>(pinned->data());
        for (int i = 0; i < 12; ++i) values[i] = base + i;
        return engine->submit(ExternalInputs{{name, {{values, desc, desc.byteSize(), 1}, pinned}}}).takeFuture();
    };
    auto first = submit_pinned(11.F);
    auto second = submit_pinned(31.F);
    auto third = submit_pinned(51.F);
    cv::Mat image(3, 5, CV_8UC3, cv::Scalar(20, 80, 160));
    auto fourth = engine->submit(image);
    auto expect_pinned = [](const InferenceResult &result, float base) {
        const auto &values = result.outputs.at("output");
        ASSERT_EQ(values.size(), 12U);
        for (int i = 0; i < 12; ++i) EXPECT_FLOAT_EQ(values[i], base + i);
    };
    expect_pinned(first.get(), 11.F);
    expect_pinned(second.get(), 31.F);
    expect_pinned(third.get(), 51.F);
    const auto actual = fourth.get().outputs.at("output");
    const auto expected = irt::model::ImageNetUtil::imageToTensorCHW(
        irt::model::ImageNetUtil::preprocessWithGeometry(image, config.preprocessSpec()).image);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-5F);
    engine->shutdown();
    EXPECT_EQ(engine->metrics().completed_batches, 2U);
}

TEST(InferenceEngineGpuTest, SubmitsOwnedPreparedDeviceAndPinnedTensors)
{
    using namespace irt::engine;
    if (!hasCudaGpu()) GTEST_SKIP() << "CUDA GPU is unavailable";
    auto config = makeGpuConfig(buildIdentityEngine(false));
    auto plan = makePipeline(false);
    auto engine = InferenceEngine::create(config, plan);
    engine->start();
    auto device = std::make_shared<irt::model::DeviceBuffer>(12);
    auto pinned = std::make_shared<irt::model::PinnedHostBuffer>(12);
    auto *values = static_cast<float *>(pinned->data());
    for (int i = 0; i < 12; ++i) values[i] = static_cast<float>(i + 5);
    cudaEvent_t ready{};
    ASSERT_EQ(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), cudaSuccess);
    std::shared_ptr<void> event_owner(ready, [](void *event) { cudaEventDestroy(static_cast<cudaEvent_t>(event)); });
    ASSERT_EQ(cudaMemcpyAsync(device->data(), values, 12 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(ready), cudaSuccess);
    auto desc = plan->tensors().at("image_device");
    auto storage = std::make_shared<std::pair<decltype(device), decltype(event_owner)>>(device, event_owner);
    ExternalTensorInput input{{device->data(), desc, 48, 1, 48}, storage, ready, 0};
    storage.reset();
    event_owner.reset();
    input.device_id = 1;
    EXPECT_THROW(engine->submit(ExternalInputs{{"image_device", input}}), irt::Exception);
    input.device_id = 0;
    input.view.capacity_bytes = 47;
    EXPECT_THROW(engine->submit(ExternalInputs{{"image_device", input}}), irt::Exception);
    input.view.capacity_bytes = 0;
    auto first = engine->submit(ExternalInputs{{"image_device", input}}).takeFuture();
    input.ready = nullptr;
    input.view.desc.memory_kind = MemoryKind::PINNED_HOST;
    input.view.data = pinned->data();
    input.owner.reset();
    EXPECT_THROW(engine->submit(ExternalInputs{{"image_device", input}}), irt::Exception);
    input.owner = pinned;
    auto second = engine->submit(ExternalInputs{{"image_device", input}}).takeFuture();
    device.reset(); pinned.reset(); input.owner.reset();
    for (auto *future : {&first, &second})
    {
        const auto result = future->get();
        auto view = result.findTensorView("output");
        ASSERT_TRUE(view);
        EXPECT_EQ(view->desc.shape, (irt::Shape{3, 2, 2}));
        ASSERT_EQ(result.outputs.at("output").size(), 12u);
        for (int i = 0; i < 12; ++i) EXPECT_FLOAT_EQ(result.outputs.at("output")[i], static_cast<float>(i + 5));
    }
}

TEST(InferenceEngineGpuTest, BindsNamedAuxiliaryTensorInput)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(true);
    auto       engine      = irt::engine::InferenceEngine::create(makeGpuConfig(engine_file), makePipeline(true));
    engine->start();

    cv::Mat image(2, 2, CV_8UC3, cv::Scalar(0, 0, 255));
    auto    result = engine
                      ->submit(image,
                               irt::engine::TensorInputMap{
                                   {"aux", std::vector<float>(12, 0.25F)}
    })
                      .get();
    ASSERT_TRUE(result.outputs.contains("output"));
    EXPECT_FLOAT_EQ(result.outputs.at("output").front(), 1.25F);
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, KeepsSameSourceFutureDeliveryInSubmitOrder)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(false);
    auto       engine = irt::engine::InferenceEngine::create(makeGpuConfig(engine_file), makePipeline(false, true));
    engine->start();

    irt::engine::RequestOptions first_options;
    first_options.source_id         = "ordered-camera";
    first_options.compatibility_key = "first";
    auto first = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(1, 0, 0)), first_options).takeFuture();
    irt::engine::RequestOptions second_options;
    second_options.source_id         = "ordered-camera";
    second_options.compatibility_key = "second";
    auto second = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(2, 0, 0)), second_options).takeFuture();

    EXPECT_EQ(second.wait_for(std::chrono::milliseconds(75)), std::future_status::timeout);
    EXPECT_EQ(first.get().source_sequence, 0U);
    EXPECT_EQ(second.get().source_sequence, 1U);
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, FlushesPendingOrderedCompletionDuringShutdown)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.execution_slots = 2;
    config.cpu_postprocess_workers = 2;
    auto engine = irt::engine::InferenceEngine::create(std::move(config), makePipeline(false, true));
    engine->start();

    irt::engine::RequestOptions first_options;
    first_options.source_id         = "shutdown-order-camera";
    first_options.compatibility_key = "first";
    auto first = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(1, 0, 0)), first_options).takeFuture();
    irt::engine::RequestOptions second_options;
    second_options.source_id         = "shutdown-order-camera";
    second_options.compatibility_key = "second";
    auto second = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(2, 0, 0)), second_options).takeFuture();

    std::thread shutdown_thread([&engine] { engine->shutdown(); });
    shutdown_thread.join();

    ASSERT_EQ(first.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    ASSERT_EQ(second.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(first.get().source_sequence, 0U);
    EXPECT_EQ(second.get().source_sequence, 1U);
    EXPECT_EQ(engine->state(), irt::engine::EngineState::Stopped);
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.inflight_batches, 0U);
    EXPECT_EQ(metrics.pinned_input_in_use, 0U);
    EXPECT_EQ(metrics.pinned_output_in_use, 0U);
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
}

TEST(InferenceEngineGpuTest, DuplicateCompletionFromProductionPollerIsExactlyOnce)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    irt::engine::priv::EngineTestOptions duplicate_options;
    duplicate_options.duplicate_completion = true;
    irt::engine::priv::EngineTestOptionsGuard duplicate_options_guard(duplicate_options);
    config.execution_slots = 1;
    config.max_batch_size = 1;
    config.opt_batch_size = 1;
    auto engine = irt::engine::InferenceEngine::create(std::move(config), makePipeline(false));
    engine->start();

    std::vector<std::future<irt::engine::InferenceResult>> futures;
    for (int index = 0; index < 4; ++index)
    {
        futures.push_back(
            engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(index, 0, 0)), irt::engine::RequestOptions{})
                .takeFuture());
    }
    for (auto &future : futures)
    {
        ASSERT_EQ(future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_TRUE(future.get().outputs.contains("output"));
    }
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.accepted_requests, 4U);
    EXPECT_EQ(metrics.completed_requests, 4U);
    EXPECT_EQ(metrics.failed_requests + metrics.cancelled_requests + metrics.timed_out_requests
                  + metrics.dropped_requests,
              0U);
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, FatalCompletionAndConcurrentShutdownConvergeExactlyOnce)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.execution_slots = 1;
    config.queue_capacity = 8;
    config.max_batch_size = 1;
    config.opt_batch_size = 1;
    irt::engine::priv::EngineTestOptions fatal_options;
    fatal_options.completion_fatal = true;
    fatal_options.completion_fatal_delay_ms = 25;
    irt::engine::priv::EngineTestOptionsGuard fatal_options_guard(fatal_options);
    auto engine = irt::engine::InferenceEngine::create(std::move(config), makePipeline(false));
    engine->start();

    std::vector<std::future<irt::engine::InferenceResult>> futures;
    for (int index = 0; index < 8; ++index)
    {
        futures.push_back(
            engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(index, 0, 0)), irt::engine::RequestOptions{})
                .takeFuture());
    }
    std::thread shutdown_thread([&engine] { engine->shutdown(); });
    shutdown_thread.join();

    size_t terminal_count = 0;
    for (auto &future : futures)
    {
        ASSERT_EQ(future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        try
        {
            (void)future.get();
        }
        catch (const irt::Exception &)
        {
        }
        ++terminal_count;
    }
    EXPECT_EQ(terminal_count, futures.size());
    const auto faults = engine->faults();
    const auto completion_fault = std::find_if(
        faults.begin(), faults.end(), [](const irt::engine::FaultRecord &fault) {
            return fault.stage == irt::engine::FaultStage::CompletionPoll && fault.fatal;
        });
    ASSERT_NE(completion_fault, faults.end());
    EXPECT_NE(completion_fault->message.find("Injected completion worker failure"), std::string::npos);
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.inflight_batches, 0U);
    EXPECT_EQ(metrics.queued_requests, 0U);
    EXPECT_EQ(metrics.pinned_input_in_use, 0U);
    EXPECT_EQ(metrics.pinned_output_in_use, 0U);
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
}

TEST(InferenceEngineGpuTest, RecordsNamedInputPreprocessFailure)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file = buildIdentityEngine(true);
    auto       engine      = irt::engine::InferenceEngine::create(makeGpuConfig(engine_file), makePipeline(true));
    engine->start();

    irt::engine::RequestOptions options;
    options.source_id = "aux-camera";
    auto request      = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 0)), {}, options);
    EXPECT_THROW(std::move(request).takeFuture().get(), irt::Exception);
    const auto faults = engine->faults();
    ASSERT_FALSE(faults.empty());
    EXPECT_EQ(faults.back().stage, irt::engine::FaultStage::CpuPreprocess);
    EXPECT_EQ(faults.back().source_id, "aux-camera");
    EXPECT_EQ(faults.back().source_sequence, 0U);
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, MemoryLimitFailureIsRecorded)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file           = buildIdentityEngine(false);
    auto       config                = makeGpuConfig(engine_file);
    config.pinned_memory_limit_bytes = 1;
    auto engine                      = irt::engine::InferenceEngine::create(std::move(config), makePipeline(false));
    EXPECT_THROW(engine->start(), irt::Exception);
    ASSERT_FALSE(engine->faults().empty());
    EXPECT_EQ(engine->faults().back().stage, irt::engine::FaultStage::Start);
}

TEST(InferenceEngineGpuTest, DeviceArenaLimitFailureIsRecorded)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    const auto engine_file           = buildIdentityEngine(false);
    auto       config                = makeGpuConfig(engine_file);
    config.device_memory_limit_bytes = 1;
    auto engine                      = irt::engine::InferenceEngine::create(std::move(config), makePipeline(false));
    EXPECT_THROW(engine->start(), irt::Exception);
    ASSERT_FALSE(engine->faults().empty());
    EXPECT_EQ(engine->faults().back().stage, irt::engine::FaultStage::Start);
    EXPECT_EQ(engine->faults().back().status, irt::Status::ERROR_OUT_OF_MEMORY);
}

TEST(InferenceEngineGpuTest, UsesMultipleDevicesWhenAvailable)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2)
    {
        GTEST_SKIP() << "Requires at least two CUDA GPUs";
    }
    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.device_ids      = {0, 1};
    auto engine            = irt::engine::InferenceEngine::create(std::move(config), makePipeline(false));
    engine->start();
    std::vector<std::future<irt::engine::InferenceResult>> futures;
    for (int index = 0; index < 8; ++index)
    {
        futures.push_back(engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, index))));
    }
    for (auto &future : futures)
    {
        EXPECT_TRUE(future.get().outputs.contains("output"));
    }
    EXPECT_TRUE(engine->faults().empty());
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, CudaResultBindingSkipsRawModelD2HAndMaterialization)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.execution_slots         = 1;
    config.cpu_preprocess_workers  = 1;
    config.cpu_postprocess_workers = 1;
    config.pinned_input_tickets    = 1;
    config.pinned_output_tickets   = 1;
    config.max_batch_size          = 1;
    config.opt_batch_size          = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.cuda_copy_first",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &cfg)
        { return std::make_unique<CopyFirstFloatCudaPostOperator>(cfg.inputs.front(), cfg.outputs.front()); }));

    const TensorDesc host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    const TensorDesc compact{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1};
    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    PipelineBuilder builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addTensor("compact", compact)
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .addNode("test.cuda_copy_first", {{"model.output"}, {"compact"}, {}})
        .addResult("compact", "compact_out")
        .bindModelInput("image_device", "image");

    auto engine = InferenceEngine::create(std::move(config), builder.build(std::move(registry)));
    engine->start();

    // Input ticket (12 floats = 48 B) + result ticket (1 float = 4 B); raw model output (48 B) is skipped.
    EXPECT_EQ(engine->metrics().pinned_memory_capacity_bytes, 48U + 4U);

    const auto result = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 128))).get();
    EXPECT_FALSE(result.outputs.contains("output"));
    ASSERT_TRUE(result.outputs.contains("compact_out"));
    ASSERT_EQ(result.outputs.at("compact_out").size(), 1U);
    EXPECT_NEAR(result.outputs.at("compact_out").front(), 128.0F / 255.0F, 1e-5F);
    engine->shutdown();
    EXPECT_EQ(engine->metrics().d2h_bytes, sizeof(float));
    EXPECT_EQ(engine->metrics().materialized_bytes, sizeof(float));
}

TEST(InferenceEngineGpuTest, ExplicitOnlyCpuPostprocessReadsModelOutputWithoutMaterializingRawTensor)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.execution_slots = 1;
    config.max_batch_size  = 1;
    config.opt_batch_size  = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.cpu_summarize",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0},
        [](const NodeConfig &cfg)
        { return std::make_unique<SummarizeTensorCpuPostOperator>(cfg.inputs.front(), "summary"); }));

    const TensorDesc    host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc    device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    PipelineBuilder builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .addNode("test.cpu_summarize", {{"model.output"}, {}, {}})
        .setModelOutputMode(ModelOutputMode::ExplicitOnly)
        .bindModelInput("image_device", "image");

    auto engine = InferenceEngine::create(std::move(config), builder.build(std::move(registry)));
    engine->start();

    const auto result = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 64))).get();
    EXPECT_FALSE(result.outputs.contains("output"));
    ASSERT_TRUE(result.outputs.contains("summary"));
    ASSERT_EQ(result.outputs.at("summary").size(), 1U);
    EXPECT_NEAR(result.outputs.at("summary").front(), 64.0F / 255.0F, 1e-5F);
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, PostprocessOnlyResultFeedsCpuPostprocessWithoutMaterialization)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.execution_slots = 1;
    config.max_batch_size  = 1;
    config.opt_batch_size  = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.cuda_copy_first",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &cfg)
        { return std::make_unique<CopyFirstFloatCudaPostOperator>(cfg.inputs.front(), cfg.outputs.front()); }));
    ASSERT_TRUE(registry->registerCreator(
        "test.cpu_summarize",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0},
        [](const NodeConfig &cfg)
        { return std::make_unique<SummarizeTensorCpuPostOperator>(cfg.inputs.front(), "final_score"); }));

    const TensorDesc    host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc    device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    const TensorDesc    compact{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1};
    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    PipelineBuilder builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addTensor("compact", compact)
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .addNode("test.cuda_copy_first", {{"model.output"}, {"compact"}, {}})
        .addNode("test.cpu_summarize", {{"result.compact_tmp"}, {}, {}})
        .addResult("compact", "compact_tmp", ResultDelivery::PostprocessOnly)
        .setModelOutputMode(ModelOutputMode::ExplicitOnly)
        .bindModelInput("image_device", "image");

    auto engine = InferenceEngine::create(std::move(config), builder.build(std::move(registry)));
    engine->start();

    const auto result = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 192))).get();
    EXPECT_FALSE(result.outputs.contains("output"));
    EXPECT_FALSE(result.outputs.contains("compact_tmp"));
    ASSERT_TRUE(result.outputs.contains("final_score"));
    ASSERT_EQ(result.outputs.at("final_score").size(), 1U);
    EXPECT_NEAR(result.outputs.at("final_score").front(), 192.0F / 255.0F, 1e-5F);
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, UnknownExplicitModelOutputFailsStartCleanly)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    auto       registry    = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    const TensorDesc    host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc    device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    PipelineBuilder builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .addModelOutput("nonexistent_output")
        .bindModelInput("image_device", "image");

    auto engine = InferenceEngine::create(std::move(config), builder.build(std::move(registry)));
    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(engine->state(), EngineState::Failed);
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.slot_count, 0U);
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
}

TEST(InferenceEngineGpuTest, SessionRunsAfterBackendDestruction)
{
    if (!hasCudaGpu())
        GTEST_SKIP() << "CUDA GPU is unavailable";

    using namespace irt::model;
    const auto file = buildIdentityEngine(false);
    IModelConfig config;
    config.setInputTensorNames({"image"});
    config.setOutputTensorNames({"output"});
    config.setInputShapes({irt::Shape{1, 3, 2, 2}});
    auto runtime = CreateBackendRuntime(ModelRuntime::Backend::TensorRT);
    runtime->load(file.string(), config, "detached");
    auto session = runtime->createSession();
    runtime.reset();

    session->setTensorShape("image", irt::Shape{1, 3, 2, 2});
    std::vector<float> pixels(12, 0.375f);
    std::vector<float> actual(12);
    const size_t bytes = pixels.size() * sizeof(float);
    DeviceBuffer input(12), output(12);
    ASSERT_EQ(cudaMemcpy(input.data(), pixels.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    const irt::BufferView bindings[] = {
        irt::BufferView::fromBytes(input.data(), bytes, irt::MemoryKind::DEVICE, "image"),
        irt::BufferView::fromBytes(output.data(), bytes, irt::MemoryKind::DEVICE, "output")};
    session->execute(bindings, {reinterpret_cast<std::uintptr_t>(cudaStreamPerThread)});
    session.reset();
    ASSERT_EQ(cudaMemcpy(actual.data(), output.data(), bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(actual, pixels);
}

TEST(InferenceEngineGpuTest, DeviceArenaReusesPreModelAndNoD2HModelOutputBlocks)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file = buildIdentityEngine(false);
    auto       make_cfg    = [&]()
    {
        auto config                    = makeGpuConfig(engine_file);
        config.execution_slots         = 1;
        config.cpu_preprocess_workers  = 1;
        config.cpu_postprocess_workers = 1;
        config.max_batch_size          = 1;
        config.opt_batch_size          = 1;
        return config;
    };

    auto build_plan = [](const ModelOutputMode mode)
    {
        auto registry = std::make_shared<OperatorRegistry>();
        registerBuiltinOperators(*registry);
        registry->registerCreator(
            "test.cuda_copy_first",
            OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0},
            [](const NodeConfig &cfg)
            { return std::make_unique<CopyFirstFloatCudaPostOperator>(cfg.inputs.front(), cfg.outputs.front()); });

        const TensorDesc    host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
        const TensorDesc    device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
        const TensorDesc    compact{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 1, 1, 1};
        irt::PreprocessSpec spec;
        spec.input_width    = 2;
        spec.input_height   = 2;
        spec.input_channels = 3;
        spec.mean           = {0.0F, 0.0F, 0.0F};
        spec.stddev         = {1.0F, 1.0F, 1.0F};

        PipelineBuilder builder;
        builder.addTensor("image_host", host)
            .addTensor("image_device", device)
            .addTensor("stage1_out", compact)
            .addTensor("stage2_out", compact)
            .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
            .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
            .addNode("test.cuda_copy_first", {{"model.output"}, {"stage1_out"}, {}})
            .addNode("test.cuda_copy_first", {{"stage1_out"}, {"stage2_out"}, {}})
            .addResult("stage2_out", "final_out")
            .setModelOutputMode(mode)
            .bindModelInput("image_device", "image");
        return builder.build(std::move(registry));
    };

    auto engine_all      = InferenceEngine::create(make_cfg(), build_plan(ModelOutputMode::All));
    auto engine_explicit = InferenceEngine::create(make_cfg(), build_plan(ModelOutputMode::ExplicitOnly));
    engine_all->start();
    testing::internal::CaptureStderr();
    EXPECT_NO_THROW(engine_explicit->start());
    const auto diagnostics = testing::internal::GetCapturedStderr();
    EXPECT_EQ(diagnostics.find("logger passed into"), std::string::npos) << diagnostics;

    // In ExplicitOnly, model.output's last_use ends at stage1_out (no D2H), allowing stage2_out to reuse
    // model.output's freed block, so total DeviceArena is strictly smaller than in All mode.
    const size_t arena_all      = engine_all->metrics().device_arena_bytes;
    const size_t arena_explicit = engine_explicit->metrics().device_arena_bytes;
    EXPECT_LT(arena_explicit, arena_all);

    cv::Mat    img(2, 2, CV_8UC3, cv::Scalar(0, 0, 200));
    const auto res = engine_explicit->submit(std::move(img)).get();
    EXPECT_TRUE(img.empty());
    ASSERT_TRUE(res.outputs.contains("final_out"));
    EXPECT_NEAR(res.outputs.at("final_out").front(), 200.0F / 255.0F, 1e-5F);

    engine_all->shutdown();
    engine_all.reset();
    const auto next = engine_explicit->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 100))).get();
    EXPECT_NEAR(next.outputs.at("final_out").front(), 100.0F / 255.0F, 1e-5F);
    engine_explicit->shutdown();
}

TEST(InferenceEngineGpuTest, EightBgraFramesShareOneSlotWorkspace)
{
    if (!hasCudaGpu())
        GTEST_SKIP();
    auto config            = makeGpuConfig(buildIdentityEngine(false, 8));
    config.execution_slots = 1;
    config.opt_batch_size = config.max_batch_size = 8;
    config.max_wait                               = std::chrono::milliseconds(100);
    auto &s                                       = config.preprocess;
    s.backend                                     = irt::PreprocessBackend::CUDA;
    s.max_source_width                            = 1280;
    s.max_source_height                           = 720;
    s.src_color                                   = irt::ColorFormat::BGRA;
    s.source_channels                             = 4;
    s.padding_mode                                = irt::PaddingMode::Letterbox;
    auto plan                                     = irt::engine::makeImagePipeline(config.preprocessSpec());
    auto engine                                   = irt::engine::InferenceEngine::create(config, plan);
    engine->start();
    const auto workspace = plan->nodes().back().config.device_scratch_bytes;
    EXPECT_GE(workspace, size_t(1280 * 720 * 3));
    EXPECT_LE(engine->metrics().device_arena_bytes, size_t(8 * 1280 * 720 * 4) + workspace + 2048);
    std::vector<std::future<irt::engine::InferenceResult>> pending;
    std::vector<std::vector<float>>                        expected;
    for (int i = 0; i < 8; ++i)
    {
        cv::Mat image(17 + i, 35 + i, CV_8UC4, cv::Scalar(i * 20, 100 + i, 200 - i * 10, 255));
        expected.push_back(irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocess(image, config.preprocessSpec())));
        pending.push_back(engine->submit(image));
    }
    for (int i = 0; i < 8; ++i)
    {
        auto out = pending[i].get().outputs.at("output");
        ASSERT_EQ(out.size(), expected[i].size());
        for (size_t k = 0; k < out.size(); ++k) EXPECT_NEAR(out[k], expected[i][k], 1e-5f);
    }
    engine->shutdown();
    EXPECT_EQ(engine->metrics().completed_batches, 1U);
}

TEST(InferenceEngineGpuTest, DynamicCudaLetterboxProcessesMixedResolutionsInSameBatch)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file             = buildIdentityEngine(false);
    auto       config                  = makeGpuConfig(engine_file);
    config.execution_slots             = 1;
    config.max_batch_size              = 4;
    config.opt_batch_size              = 4;
    config.max_wait                    = std::chrono::milliseconds(50);
    config.preprocess.backend          = irt::PreprocessBackend::CUDA;
    config.preprocess.padding_mode     = irt::PaddingMode::Letterbox;
    config.preprocess.max_source_width = 8;
    config.preprocess.max_source_height = 8;
    config.preprocess.input_width      = 2;
    config.preprocess.input_height     = 2;
    config.preprocess.input_channels   = 3;
    config.preprocess.mean             = {0.0F, 0.0F, 0.0F};
    config.preprocess.stddev           = {1.0F, 1.0F, 1.0F};
    config.preprocess.pad_value        = 114.0F;

    auto plan   = irt::engine::makeImagePipeline(config.preprocessSpec());
    auto engine = InferenceEngine::create(config, std::move(plan));
    engine->start();

    const std::vector<cv::Mat> images = {
        cv::Mat(2, 4, CV_8UC3, cv::Scalar(10, 60, 200)),
        cv::Mat(4, 6, CV_8UC3, cv::Scalar(30, 120, 180)),
        cv::Mat(5, 3, CV_8UC3, cv::Scalar(90, 40, 240)),
    };

    std::vector<std::future<InferenceResult>> futures;
    futures.reserve(images.size());
    for (const auto &img : images)
    {
        futures.push_back(engine->submit(img));
    }

    for (size_t i = 0; i < images.size(); ++i)
    {
        const auto res = futures[i].get();
        ASSERT_TRUE(res.outputs.contains("output"));
        const auto ref = irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocessWithGeometry(images[i], config.preprocessSpec()).image);
        const auto &actual = res.outputs.at("output");
        ASSERT_EQ(actual.size(), ref.size());
        for (size_t k = 0; k < ref.size(); ++k)
        {
            EXPECT_NEAR(actual[k], ref[k], 1e-2F) << "image " << i << " element " << k;
        }
    }

    // Oversized image beyond max_source_width (8) must fail cleanly without corrupting the engine.
    cv::Mat oversized(4, 9, CV_8UC3, cv::Scalar(1, 2, 3));
    EXPECT_THROW((void)engine->submit(oversized).get(), irt::Exception);

    // Subsequent valid request still succeeds cleanly.
    const auto after = engine->submit(images.front()).get();
    EXPECT_TRUE(after.outputs.contains("output"));
    engine->shutdown();
}

TEST(InferenceEngineGpuTest, DynamicCudaDirectResizeCenterCropAndBgraLetterbox)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    const auto engine_file = buildIdentityEngine(false);

    // 1. Dynamic CUDA DirectResize with mixed sizes.
    {
        auto config                         = makeGpuConfig(engine_file);
        config.execution_slots              = 1;
        config.max_batch_size               = 2;
        config.opt_batch_size               = 2;
        config.preprocess.backend           = irt::PreprocessBackend::CUDA;
        config.preprocess.padding_mode      = irt::PaddingMode::DirectResize;
        config.preprocess.max_source_width  = 8;
        config.preprocess.max_source_height = 8;
        config.preprocess.input_width       = 2;
        config.preprocess.input_height      = 2;
        config.preprocess.mean              = {0.0F, 0.0F, 0.0F};
        config.preprocess.stddev            = {1.0F, 1.0F, 1.0F};

        auto engine = InferenceEngine::create(config, irt::engine::makeImagePipeline(config.preprocessSpec()));
        engine->start();
        const cv::Mat img(3, 5, CV_8UC3, cv::Scalar(20, 80, 160));
        const auto    res = engine->submit(img).get();
        const auto    ref = irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocessWithGeometry(img, config.preprocessSpec()).image);
        ASSERT_EQ(res.outputs.at("output").size(), ref.size());
        for (size_t k = 0; k < ref.size(); ++k)
        {
            EXPECT_NEAR(res.outputs.at("output")[k], ref[k], 1e-2F);
        }
        engine->shutdown();
    }

    // 2. Dynamic CUDA CenterCrop (non-1:1 resize 6x4 -> 3x2 -> 2x2) + extreme aspect ratio rejection.
    {
        auto config                         = makeGpuConfig(engine_file);
        config.execution_slots              = 1;
        config.max_batch_size               = 1;
        config.opt_batch_size               = 1;
        config.preprocess.backend           = irt::PreprocessBackend::CUDA;
        config.preprocess.padding_mode      = irt::PaddingMode::CenterCrop;
        config.preprocess.max_source_width  = 8;
        config.preprocess.max_source_height = 4;
        config.preprocess.input_width       = 2;
        config.preprocess.input_height      = 2;
        config.preprocess.mean              = {0.0F, 0.0F, 0.0F};
        config.preprocess.stddev            = {1.0F, 1.0F, 1.0F};

        auto engine = InferenceEngine::create(config, irt::engine::makeImagePipeline(config.preprocessSpec()));
        engine->start();

        // 6x4 scales to 3x2 (<= 8x4 capacity), then crops to 2x2.
        const cv::Mat img(4, 6, CV_8UC3, cv::Scalar(15, 75, 225));
        const auto    res = engine->submit(img).get();
        const auto    ref = irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocessWithGeometry(img, config.preprocessSpec()).image);
        ASSERT_EQ(res.outputs.at("output").size(), ref.size());
        for (size_t k = 0; k < ref.size(); ++k)
        {
            EXPECT_NEAR(res.outputs.at("output")[k], ref[k], 1e-2F);
        }

        // Extreme strip 10x1 exceeds max_source_width (8) and fails cleanly at cpu.copy_image.
        const cv::Mat strip_bad(1, 10, CV_8UC3, cv::Scalar(50, 100, 150));
        EXPECT_THROW((void)engine->submit(strip_bad).get(), irt::Exception);
        engine->shutdown();
    }

    // 2b. Extreme aspect ratio within max_source bounds: only the requested crop is written.
    {
        auto config                         = makeGpuConfig(engine_file);
        config.execution_slots              = 1;
        config.max_batch_size               = 1;
        config.opt_batch_size               = 1;
        config.preprocess.backend           = irt::PreprocessBackend::CUDA;
        config.preprocess.padding_mode      = irt::PaddingMode::CenterCrop;
        config.preprocess.max_source_width  = 6;
        config.preprocess.max_source_height = 2;
        config.preprocess.input_width       = 2;
        config.preprocess.input_height      = 2;
        config.preprocess.mean              = {0.0F, 0.0F, 0.0F};
        config.preprocess.stddev            = {1.0F, 1.0F, 1.0F};

        auto engine = InferenceEngine::create(config, irt::engine::makeImagePipeline(config.preprocessSpec()));
        engine->start();

        cv::Mat extreme_strip(1, 6, CV_8UC3);
        for (int x = 0; x < 6; ++x) extreme_strip.at<cv::Vec3b>(0, x) = cv::Vec3b(15*x, 30*x, 45*x);
        const auto actual = engine->submit(extreme_strip).get().outputs.at("output");
        const auto expected = irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocessWithGeometry(extreme_strip, config.preprocessSpec()).image);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1.0F/255.0F);
        engine->shutdown();
    }

    // 3. Dynamic CUDA BGRA -> RGB channel conversion followed by Letterbox.
    {
        auto config                         = makeGpuConfig(engine_file);
        config.execution_slots              = 1;
        config.max_batch_size               = 1;
        config.opt_batch_size               = 1;
        config.preprocess.backend           = irt::PreprocessBackend::CUDA;
        config.preprocess.padding_mode      = irt::PaddingMode::Letterbox;
        config.preprocess.src_color         = irt::ColorFormat::BGRA;
        config.preprocess.dst_color         = irt::ColorFormat::RGB;
        config.preprocess.source_channels   = 4;
        config.preprocess.input_channels    = 3;
        config.preprocess.max_source_width  = 8;
        config.preprocess.max_source_height = 8;
        config.preprocess.input_width       = 2;
        config.preprocess.input_height      = 2;
        config.preprocess.mean              = {0.0F, 0.0F, 0.0F};
        config.preprocess.stddev            = {1.0F, 1.0F, 1.0F};

        auto engine = InferenceEngine::create(config, irt::engine::makeImagePipeline(config.preprocessSpec()));
        engine->start();

        const cv::Mat bgra(2, 4, CV_8UC4, cv::Scalar(10, 80, 210, 255));
        const auto    res = engine->submit(bgra).get();
        const auto    ref = irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocessWithGeometry(bgra, config.preprocessSpec()).image);
        ASSERT_EQ(res.outputs.at("output").size(), ref.size());
        for (size_t k = 0; k < ref.size(); ++k)
        {
            EXPECT_NEAR(res.outputs.at("output")[k], ref[k], 1e-2F);
        }
        engine->shutdown();
    }
}

TEST(InferenceEngineGpuTest, MaterializesNonFloat32CudaResultIntoTypedTensors)
{
    if (!hasCudaGpu())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    using namespace irt::engine;

    class WriteInt32CudaPostOperator final : public IOperator
    {
    public:
        OperatorContract contract() const override
        {
            return {ExecutionKind::CUDA, PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0};
        }

        void execute(OperatorContext &context) override
        {
            auto         &dst = context.tensors.at("top_ids");
            const int32_t values[2]{42 + context.request_index, 99 + context.request_index};
            const auto    err = cudaMemcpyAsync(dst.dataForRequest(context.request_index), values, sizeof(values),
                                             cudaMemcpyHostToDevice, context.stream);
            if (err != cudaSuccess)
            {
                throw irt::Exception(irt::Status::ERROR_DEVICE, "WriteInt32CudaPostOperator memcpy failed");
            }
            // Wait on stream before stack buffer 'values' goes out of scope.
            if (cudaStreamSynchronize(context.stream) != cudaSuccess)
            {
                throw irt::Exception(irt::Status::ERROR_DEVICE, "WriteInt32CudaPostOperator sync failed");
            }
        }
    };

    const auto engine_file = buildIdentityEngine(false);
    auto       config      = makeGpuConfig(engine_file);
    config.execution_slots = 1;
    config.max_batch_size  = 1;
    config.opt_batch_size  = 1;

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    ASSERT_TRUE(registry->registerCreator(
        "test.cuda_write_i32",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_POSTPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &) { return std::make_unique<WriteInt32CudaPostOperator>(); }));

    const TensorDesc    host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    const TensorDesc    device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    const TensorDesc    ids_desc{TensorDataType::I32, TensorLayout::Opaque, MemoryKind::DEVICE, irt::Shape{2}};
    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    PipelineBuilder builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addTensor("top_ids", ids_desc)
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .addNode("test.cuda_write_i32", {{"model.output"}, {"top_ids"}, {}})
        .addResult("top_ids", "top_ids", ResultDelivery::OutputAndPostprocess)
        .setModelOutputMode(ModelOutputMode::ExplicitOnly)
        .bindModelInput("image_device", "image");

    auto engine = InferenceEngine::create(std::move(config), builder.build(std::move(registry)));
    engine->start();

    const auto res = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 128))).get();
    EXPECT_FALSE(res.outputs.contains("output"));
    EXPECT_FALSE(res.outputs.contains("top_ids"));
    ASSERT_TRUE(res.tensors.contains("top_ids"));
    EXPECT_EQ(res.tensors.at("top_ids").dataType(), TensorDataType::I32);
    EXPECT_EQ(res.tensors.at("top_ids").shape(), (irt::Shape{2}));
    EXPECT_EQ(res.tensors.at("top_ids").asSpan<int32_t>()[0], 42);
    EXPECT_EQ(res.tensors.at("top_ids").asSpan<int32_t>()[1], 99);
    engine->shutdown();
}

} // namespace

TEST(InferenceEngineGpuTest, BothImagePipelinesMatchOpenCvForPitchedBgra)
{
    if (!hasCudaGpu())
        GTEST_SKIP();
    const auto file = buildIdentityEngine(false);
    cv::Mat    backing(7, 13, CV_8UC4);
    cv::RNG(42).fill(backing, cv::RNG::UNIFORM, 0, 256);
    const auto image = backing(cv::Rect(2, 1, 9, 5));
    for (auto mode : {irt::PaddingMode::DirectResize, irt::PaddingMode::CenterCrop, irt::PaddingMode::Letterbox})
    {
        auto config           = makeGpuConfig(file);
        config.max_batch_size = config.opt_batch_size = 1;
        auto &spec                                    = config.preprocess;
        spec.input_height = spec.input_width = 2;
        spec.max_source_width                = 13;
        spec.max_source_height               = 7;
        spec.source_channels                 = 4;
        spec.src_color                       = irt::ColorFormat::BGRA;
        spec.dst_color                       = irt::ColorFormat::RGB;
        spec.padding_mode                    = mode;
        spec.pad_value                       = 113.75f;
        const auto expected                  = irt::model::ImageNetUtil::imageToTensorCHW(
            irt::model::ImageNetUtil::preprocess(image, config.preprocessSpec()));
        for (auto backend : {irt::PreprocessBackend::CPU, irt::PreprocessBackend::CUDA})
        {
            spec.backend = backend;
            auto engine
                = irt::engine::InferenceEngine::create(config, irt::engine::makeImagePipeline(config.preprocessSpec()));
            engine->start();
            const auto actual = engine->submit(image).get().outputs.at("output");
            engine->shutdown();
            ASSERT_EQ(actual.size(), expected.size());
            for (size_t i = 0; i < expected.size(); ++i)
                EXPECT_NEAR(actual[i], expected[i], std::abs(spec.scale / spec.stddev[i / 4]) + 1e-5f)
                    << "CHW element " << i;
        }
    }
}
