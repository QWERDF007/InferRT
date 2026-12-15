#include "../../src/engine/priv/EngineSlot.hpp"
#include "../../src/engine/priv/EngineTestHooks.hpp"
#include "../../src/model/priv/BackendRuntime.hpp"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/InferenceEngine.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

using irt::engine::EngineConfig;
using irt::engine::PipelinePlan;
using irt::engine::TensorDataType;
using irt::engine::TensorLayout;
using irt::engine::MemoryKind;

class FakeSession final : public irt::ITensorRuntimeSession
{
public:
    irt::Shape tensorShape(const std::string &) const override
    {
        return shape_;
    }

    irt::TensorDataType tensorDataType(const std::string &) const override
    {
        return irt::TensorDataType::F32;
    }

    void setTensorShape(const std::string &, const irt::Shape &shape) override
    {
        shape_ = shape;
    }

    void execute(std::span<const irt::BufferView> buffers, irt::ExecuteOptions options) override
    {
        ASSERT_EQ(buffers.size(), 2U);
        ASSERT_NE(buffers[0].data, nullptr);
        ASSERT_NE(buffers[1].data, nullptr);
        ASSERT_EQ(buffers[0].bytes_per_request, buffers[1].bytes_per_request);
        ASSERT_EQ(cudaMemcpyAsync(buffers[1].data, buffers[0].data, buffers[0].bytes_per_request,
                                  cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(options.stream)),
                  cudaSuccess);
    }

private:
    irt::Shape shape_{1, 3, 2, 2};
};

class FakeRuntimePlan final : public irt::IExecutionPlan
{
public:
    mutable size_t sessions_created{0};
    std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override
    {
        ++sessions_created;
        return std::make_unique<FakeSession>();
    }

    void executeSession(irt::ITensorRuntimeSession &session, std::span<const irt::BufferView> buffers,
                        irt::ExecuteOptions options) const override
    {
        auto normalized = irt::normalizeExecutionBuffers(buffers, input_infos_, output_infos_);
        session.execute(normalized, options);
    }

    std::vector<irt::TensorInfo> inputs() const override
    {
        return input_infos_;
    }

    std::vector<irt::TensorInfo> outputs() const override
    {
        return output_infos_;
    }

    irt::ExecutionCapabilities capabilities() const noexcept override
    {
        return {.supports_dynamic_batch = true, .supports_feature_outputs = false, .fixed_batch_size = 0, .session_device_memory_bytes = 4096};
    }

private:
    std::vector<irt::TensorInfo> input_infos_{
        {"image",
         {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::DEVICE, irt::Shape{1, 3, 2, 2}},
         irt::TensorIOMode::Input}};
    std::vector<irt::TensorInfo> output_infos_{
        {"output",
         {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::DEVICE, irt::Shape{1, 3, 2, 2}},
         irt::TensorIOMode::Output}};
};

std::atomic<int> g_factory_calls{0};
std::atomic<int> g_fail_on_call{0};

std::shared_ptr<irt::IExecutionPlan> fakeRuntimeFactory(
    const EngineConfig &, int, const PipelinePlan *)
{
    const int call = g_factory_calls.fetch_add(1) + 1;
    if (g_fail_on_call.load() == call)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "injected runtime plan factory failure at call %d", call);
    }
    return std::make_shared<FakeRuntimePlan>();
}

class RuntimeFactoryGuard final
{
public:
    explicit RuntimeFactoryGuard(const int fail_on_call)
    {
        g_factory_calls = 0;
        g_fail_on_call  = fail_on_call;
        irt::engine::priv::SetEngineRuntimePlanFactoryOverride(&fakeRuntimeFactory);
    }

    ~RuntimeFactoryGuard()
    {
        irt::engine::priv::SetEngineRuntimePlanFactoryOverride(nullptr);
        g_fail_on_call = 0;
    }
};

class RuntimeBackendFactoryGuard final
{
public:
    explicit RuntimeBackendFactoryGuard(std::unique_ptr<irt::model::IBackendRuntime> (*factory)(
        irt::model::ModelRuntime::Backend))
    {
        irt::model::SetBackendRuntimeFactoryOverride(factory);
    }

    ~RuntimeBackendFactoryGuard()
    {
        irt::model::SetBackendRuntimeFactoryOverride(nullptr);
    }
};

struct RuntimeShapeFixture
{
    bool dynamic_batch{false};
    int  fixed_batch{1};
};

RuntimeShapeFixture *g_runtime_shape_fixture = nullptr;

class ShapeContractBackend final : public irt::model::IBackendRuntime
{
public:
    explicit ShapeContractBackend(const RuntimeShapeFixture &fixture) : fixture_(fixture) {}

    irt::model::ModelRuntime::Backend backend() const noexcept override
    {
        return irt::model::ModelRuntime::Backend::TensorRT;
    }

    void load(const std::string &, const irt::model::IModelConfig &, const std::string &) override {}

    std::vector<std::string> ioTensorNames(irt::TensorIOMode mode) const override
    {
        return mode == irt::TensorIOMode::Input ? std::vector<std::string>{"input"}
                                                : std::vector<std::string>{"output"};
    }

    irt::MemoryKind ioMemoryKind(irt::TensorIOMode mode) const noexcept override
    {
        (void)mode;
        return irt::MemoryKind::DEVICE;
    }

    irt::Shape tensorShape(const std::string &name) const override
    {
        if (name == "input")
        {
            return irt::Shape{fixture_.fixed_batch, 3, 2, 2};
        }
        if (name == "output")
        {
            return irt::Shape{fixture_.fixed_batch, 3, 2, 2};
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "unknown fixture tensor: %s", name.c_str());
    }

    bool isInputBatchDynamic(const std::string &name) const override
    {
        if (name != "input")
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "unknown fixture input: %s", name.c_str());
        }
        return fixture_.dynamic_batch;
    }

    irt::TensorDataType tensorDataType(const std::string &name) const override
    {
        if (name != "input" && name != "output")
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "unknown fixture tensor: %s", name.c_str());
        }
        return irt::TensorDataType::F32;
    }

    void setTensorShape(const std::string &, const irt::Shape &) override {}

    void executeNormalized(std::span<const irt::BufferView>, irt::ExecuteOptions) override {}

private:
    const RuntimeShapeFixture &fixture_;
};

std::unique_ptr<irt::model::IBackendRuntime> shapeContractBackendFactory(
    const irt::model::ModelRuntime::Backend backend)
{
    if (backend != irt::model::ModelRuntime::Backend::TensorRT || g_runtime_shape_fixture == nullptr)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "unexpected backend in shape contract test");
    }
    return std::make_unique<ShapeContractBackend>(*g_runtime_shape_fixture);
}

EngineConfig makeRuntimePlanConfig(const int min_batch, const int opt_batch, const int max_batch)
{
    EngineConfig config;
    config.model_name         = "shape_contract_engine";
    config.engine_file        = "shape_contract.engine";
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size      = min_batch;
    config.opt_batch_size      = opt_batch;
    config.max_batch_size      = max_batch;
    return config;
}

std::shared_ptr<const PipelinePlan> makePipeline()
{
    auto registry = std::make_shared<irt::engine::OperatorRegistry>();
    irt::engine::registerBuiltinOperators(*registry);

    irt::engine::TensorDesc host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    irt::engine::TensorDesc device{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::DEVICE, 2, 2, 3};
    irt::engine::PipelineBuilder builder;
    builder.addTensor("image_host", host)
        .addTensor("image_device", device)
        .addNode("cpu.image_to_tensor",
                  {{},
                   {"image_host"},
                   irt::engine::CpuImageToTensorOptions{[]
                                                        {
                                                            irt::PreprocessSpec spec;
                                                            spec.input_width    = 2;
                                                            spec.input_height   = 2;
                                                            spec.input_channels = 3;
                                                            spec.mean           = {0.0F, 0.0F, 0.0F};
                                                            spec.stddev         = {1.0F, 1.0F, 1.0F};
                                                            return spec;
                                                        }()}})
        .addNode("cuda.upload", {{"image_host"}, {"image_device"}, {}})
        .bindModelInput("image_device", "image");
    return builder.build(std::move(registry));
}

EngineConfig makeConfig()
{
    EngineConfig config;
    config.model_name              = "fake_runtime_engine";
    config.engine_file             = "unused.engine";
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size          = 1;
    config.opt_batch_size          = 1;
    config.max_batch_size          = 1;
    config.execution_slots         = 1;
    config.cpu_preprocess_workers  = 1;
    config.cpu_postprocess_workers = 1;
    return config;
}

bool hasCudaDevice()
{
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

TEST(EngineRuntimePlanContractTest, ExposesTheSharedCoreTensorDescriptorContract)
{
    static_assert(std::is_base_of_v<irt::IExecutionDescriptor, irt::IExecutionPlan>);

    RuntimeFactoryGuard guard(0);
    auto plan = irt::engine::priv::CreateEngineRuntimePlan(makeConfig(), 0, nullptr);
    const auto input_infos  = plan->inputs();
    const auto output_infos = plan->outputs();

    ASSERT_EQ(input_infos.size(), 1U);
    ASSERT_EQ(output_infos.size(), 1U);
    EXPECT_EQ(input_infos.front().name, "image");
    EXPECT_EQ(input_infos.front().mode, irt::TensorIOMode::Input);
    EXPECT_EQ(input_infos.front().desc.data_type, irt::TensorDataType::F32);
    EXPECT_EQ(input_infos.front().desc.memory_kind, irt::MemoryKind::DEVICE);
    EXPECT_EQ(output_infos.front().name, "output");
    EXPECT_EQ(output_infos.front().mode, irt::TensorIOMode::Output);
    EXPECT_EQ(output_infos.front().desc.data_type, irt::TensorDataType::F32);
    EXPECT_EQ(output_infos.front().desc.memory_kind, irt::MemoryKind::DEVICE);
}

TEST(EngineRuntimeFactoryTest, ValidFakeSessionTraversesProductionExecutionChain)
{
    if (!hasCudaDevice())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    RuntimeFactoryGuard guard(0);
    auto engine = irt::engine::InferenceEngine::create(makeConfig(), makePipeline());
    ASSERT_NO_THROW(engine->start());

    const auto result = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(7, 8, 9))).get();
    ASSERT_TRUE(result.outputs.contains("output"));
    EXPECT_EQ(result.outputs.at("output").size(), 12U);
    engine->shutdown();
}

TEST(EngineRuntimeFactoryTest, FactoryFailureRollsBackBeforeAnySlotIsPublished)
{
    if (!hasCudaDevice())
    {
        GTEST_SKIP() << "CUDA GPU is unavailable";
    }
    auto config          = makeConfig();
    config.device_ids    = {0, 1};
    config.execution_slots = 2;
    RuntimeFactoryGuard guard(2);
    auto engine = irt::engine::InferenceEngine::create(std::move(config), makePipeline());

    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(g_factory_calls.load(), 2);
    EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.queued_requests, 0U);
    EXPECT_EQ(metrics.inflight_batches, 0U);
    EXPECT_EQ(metrics.pinned_input_in_use, 0U);
    EXPECT_EQ(metrics.pinned_output_in_use, 0U);
    EXPECT_EQ(metrics.pinned_memory_capacity_bytes, 0U);
    EXPECT_EQ(metrics.device_arena_bytes, 0U);
    ASSERT_FALSE(engine->faults().empty());
    EXPECT_NE(engine->faults().back().message.find("factory failure"), std::string::npos);
}

TEST(EngineRuntimeFactoryTest, ReservationsCannotWrapDeviceBudget)
{
    using irt::engine::priv::validateDeviceMemoryBudget;
    EXPECT_NO_THROW(validateDeviceMemoryBudget(128, 100, 28));
    for (auto [sessions, arena] : {std::pair<size_t, size_t>{129, 0}, {100, 29}, {SIZE_MAX, SIZE_MAX}})
    {
        try { validateDeviceMemoryBudget(128, sessions, arena); FAIL() << "over-budget allocation accepted"; }
        catch (const irt::Exception &error) { EXPECT_EQ(error.code(), irt::Status::ERROR_OUT_OF_MEMORY); }
    }
}

TEST(EngineRuntimeFactoryTest, RejectsAggregateActivationBudgetBeforeCreatingAnySession)
{
    auto config = makeConfig();
    config.execution_slots = 2;
    config.device_memory_limit_bytes = 8191;
    auto plan = std::make_shared<FakeRuntimePlan>();
    auto engine = irt::engine::InferenceEngine::create(std::move(config), makePipeline(), plan);
    EXPECT_THROW(engine->start(), irt::Exception);
    ASSERT_FALSE(engine->faults().empty());
    EXPECT_EQ(engine->faults().back().status, irt::Status::ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(plan->sessions_created, 0U);
}

TEST(EngineRuntimeFactoryTest, MissingConfiguredOutputFailsBeforeCreatingSessions)
{
    auto config = makeConfig();
    config.output_tensor_names = {"missing_out"};
    auto plan = std::make_shared<FakeRuntimePlan>();
    auto engine = irt::engine::InferenceEngine::create(config, makePipeline(), plan);
    EXPECT_THROW(engine->start(), irt::Exception);
    EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);
    EXPECT_EQ(plan->sessions_created, 0U);
}

TEST(EngineRuntimeFactoryTest, ReportsAndBudgetsSessionMemoryWithArenas)
{
    if (!hasCudaDevice()) GTEST_SKIP() << "CUDA GPU is unavailable";
    auto config = makeConfig();
    config.execution_slots = 2;
    auto create = [&] { return irt::engine::InferenceEngine::create(config, makePipeline(), std::make_shared<FakeRuntimePlan>()); };
    auto engine = create();
    engine->start();
    const auto running = engine->metrics();
    EXPECT_EQ(running.session_device_memory_bytes, 8192U);
    config.device_memory_limit_bytes = running.device_arena_bytes + 8192;
    engine->shutdown();
    EXPECT_EQ(engine->metrics().session_device_memory_bytes, 0U);
    engine = create();
    EXPECT_NO_THROW(engine->start());
    engine->shutdown();
    --config.device_memory_limit_bytes;
    engine = create();
    EXPECT_THROW(engine->start(), irt::Exception);
    ASSERT_FALSE(engine->faults().empty());
    EXPECT_EQ(engine->faults().back().status, irt::Status::ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(engine->metrics().session_device_memory_bytes, 0U);
}

TEST(ModelRuntimePlanShapeTest, DetectsFixedBatchFromStaticEngineMetadata)
{
    RuntimeShapeFixture fixture;
    g_runtime_shape_fixture = &fixture;
    RuntimeBackendFactoryGuard guard(&shapeContractBackendFactory);

    auto plan = irt::engine::priv::CreateEngineRuntimePlan(makeRuntimePlanConfig(1, 1, 1), 0, nullptr);
    EXPECT_EQ(plan->capabilities().fixed_batch_size, 1);

    g_runtime_shape_fixture = nullptr;
}

TEST(ModelRuntimePlanShapeTest, RejectsDynamicConfigForStaticEngineAtStartup)
{
    RuntimeShapeFixture fixture;
    g_runtime_shape_fixture = &fixture;
    RuntimeBackendFactoryGuard guard(&shapeContractBackendFactory);

    try
    {
        const auto plan = irt::engine::priv::CreateEngineRuntimePlan(makeRuntimePlanConfig(1, 4, 8), 0, nullptr);
        (void)plan;
        FAIL() << "A dynamic batch range must be rejected for a static engine";
    }
    catch (const irt::Exception &error)
    {
        EXPECT_EQ(error.code(), irt::Status::ERROR_INVALID_ARGUMENT);
        EXPECT_NE(std::string(error.msg()).find("static TensorRT engine"), std::string::npos);
    }

    g_runtime_shape_fixture = nullptr;
}

TEST(ModelRuntimePlanShapeTest, RejectsFixedConfigThatDoesNotMatchStaticEngine)
{
    RuntimeShapeFixture fixture;
    fixture.fixed_batch       = 1;
    g_runtime_shape_fixture   = &fixture;
    RuntimeBackendFactoryGuard guard(&shapeContractBackendFactory);

    try
    {
        const auto plan = irt::engine::priv::CreateEngineRuntimePlan(makeRuntimePlanConfig(2, 2, 2), 0, nullptr);
        (void)plan;
        FAIL() << "A fixed batch mismatch must be rejected at startup";
    }
    catch (const irt::Exception &error)
    {
        EXPECT_EQ(error.code(), irt::Status::ERROR_INVALID_ARGUMENT);
        EXPECT_NE(std::string(error.msg()).find("does not match static TensorRT engine"), std::string::npos);
    }

    g_runtime_shape_fixture = nullptr;
}

TEST(ModelRuntimePlanShapeTest, LeavesDynamicEngineWithoutFixedBatch)
{
    RuntimeShapeFixture fixture;
    fixture.dynamic_batch      = true;
    g_runtime_shape_fixture    = &fixture;
    RuntimeBackendFactoryGuard guard(&shapeContractBackendFactory);

    const auto plan = irt::engine::priv::CreateEngineRuntimePlan(makeRuntimePlanConfig(1, 4, 8), 0, nullptr);
    EXPECT_EQ(plan->capabilities().fixed_batch_size, 0);
    ASSERT_FALSE(plan->inputs().empty());
    EXPECT_EQ(plan->inputs().front().desc.shape[0], -1);

    g_runtime_shape_fixture = nullptr;
}

TEST(ModelRuntimePlanShapeTest, LoadedStaticBatchAllowsSmallerAdmissionMinBatch)
{
    RuntimeShapeFixture fixture;
    fixture.fixed_batch       = 2;
    fixture.dynamic_batch     = false;
    g_runtime_shape_fixture   = &fixture;
    RuntimeBackendFactoryGuard guard(&shapeContractBackendFactory);

    const auto plan = irt::engine::priv::CreateEngineRuntimePlan(makeRuntimePlanConfig(1, 2, 2), 0, nullptr);
    EXPECT_EQ(plan->capabilities().fixed_batch_size, 2);

    g_runtime_shape_fixture = nullptr;
}

class HostContractBackend final : public irt::model::IBackendRuntime
{
public:
    explicit HostContractBackend(const irt::model::ModelRuntime::Backend kind)
        : backend_kind_(kind)
    {
    }

    irt::model::ModelRuntime::Backend backend() const noexcept override { return backend_kind_; }

    void load(const std::string &, const irt::model::IModelConfig &, const std::string &) override {}

    std::vector<std::string> ioTensorNames(irt::TensorIOMode mode) const override
    {
        return mode == irt::TensorIOMode::Input ? std::vector<std::string>{"input"}
                                                : std::vector<std::string>{"output"};
    }

    irt::MemoryKind ioMemoryKind(irt::TensorIOMode) const noexcept override { return irt::MemoryKind::HOST; }

    irt::Shape tensorShape(const std::string &name) const override
    {
        if (name == "input" || name == "output")
        {
            return irt::Shape{-1, 3, 2, 2};
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "unknown host fixture tensor: %s", name.c_str());
    }

    bool isInputBatchDynamic(const std::string &name) const override
    {
        if (name != "input")
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "unknown host fixture input: %s", name.c_str());
        }
        return true;
    }

    irt::TensorDataType tensorDataType(const std::string &) const override { return irt::TensorDataType::F32; }

    void setTensorShape(const std::string &, const irt::Shape &) override {}

    void executeNormalized(std::span<const irt::BufferView>, irt::ExecuteOptions) override {}

private:
    irt::model::ModelRuntime::Backend backend_kind_;
};

std::unique_ptr<irt::model::IBackendRuntime> hostContractBackendFactory(const irt::model::ModelRuntime::Backend backend)
{
    if (backend != irt::model::ModelRuntime::Backend::ONNXRuntime
        && backend != irt::model::ModelRuntime::Backend::OpenVINO)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "expected ONNXRuntime or OpenVINO backend");
    }
    return std::make_unique<HostContractBackend>(backend);
}

struct HostPlanProbe
{
    std::mutex              mutex;
    std::condition_variable cv;
    int                     active{0};
    int                     max_active{0};
    int                     target_parallel{0};
    std::atomic<int>        executions{0};
    std::atomic<int>        last_batch_size{0};
    std::atomic<bool>       padded_tail_all_zero{true};
};

class FakeHostSession final : public irt::ITensorRuntimeSession
{
public:
    FakeHostSession(const int fixed_batch, const bool two_outputs, std::shared_ptr<HostPlanProbe> probe)
        : fixed_batch_(fixed_batch)
        , two_outputs_(two_outputs)
        , probe_(std::move(probe))
    {
        if (fixed_batch_ > 0)
        {
            shape_ = irt::Shape{fixed_batch_, 3, 2, 2};
        }
    }

    irt::Shape tensorShape(const std::string &name) const override
    {
        if (name == "image" || name == "output" || (two_outputs_ && name == "aux_drop"))
        {
            return shape_;
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown host tensor: %s", name.c_str());
    }

    irt::TensorDataType tensorDataType(const std::string &) const override { return irt::TensorDataType::F32; }

    void setTensorShape(const std::string &name, const irt::Shape &shape) override
    {
        if (name != "image")
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown host input tensor: %s", name.c_str());
        }
        if (fixed_batch_ > 0 && shape[0] != fixed_batch_)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Fixed host batch mismatch");
        }
        shape_ = shape;
    }

    void execute(std::span<const irt::BufferView> buffers, irt::ExecuteOptions options) override
    {
        (void)options;
        const size_t expected_buffers = two_outputs_ ? 3U : 2U;
        if (buffers.size() != expected_buffers)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unexpected host buffer count");
        }

        if (probe_)
        {
            probe_->executions.fetch_add(1, std::memory_order_relaxed);
            probe_->last_batch_size.store(static_cast<int>(shape_[0]), std::memory_order_relaxed);
            if (probe_->target_parallel > 1)
            {
                std::unique_lock lock(probe_->mutex);
                ++probe_->active;
                probe_->max_active = std::max(probe_->max_active, probe_->active);
                probe_->cv.notify_all();
                probe_->cv.wait_for(lock, std::chrono::milliseconds(500),
                                    [this] { return probe_->max_active >= probe_->target_parallel; });
            }
        }

        const size_t total_elements = shape_.elementCount();
        const size_t total_bytes    = total_elements * sizeof(float);
        const auto  *src            = static_cast<const float *>(buffers[0].data);
        const bool reversed = two_outputs_ && buffers[1].tensor_name == "aux_drop";
        auto *dst = static_cast<float *>(buffers[reversed ? 2 : 1].data);
        if (probe_ && fixed_batch_ > 1)
        {
            const size_t per_req = total_elements / static_cast<size_t>(fixed_batch_);
            for (size_t i = per_req; i < total_elements; ++i)
            {
                if (src[i] != 0.0F)
                {
                    probe_->padded_tail_all_zero.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        }
        std::memcpy(dst, src, total_bytes);
        if (two_outputs_)
        {
            auto *aux = static_cast<float *>(buffers[reversed ? 1 : 2].data);
            for (size_t i = 0; i < total_elements; ++i)
            {
                aux[i] = src[i] * 2.0F;
            }
        }

        if (probe_ && probe_->target_parallel > 1)
        {
            std::lock_guard lock(probe_->mutex);
            --probe_->active;
        }
    }

private:
    int                            fixed_batch_{0};
    bool                           two_outputs_{false};
    irt::Shape                     shape_{1, 3, 2, 2};
    std::shared_ptr<HostPlanProbe> probe_;
};

class FakeHostRuntimePlan final : public irt::IExecutionPlan
{
public:
    explicit FakeHostRuntimePlan(const int fixed_batch = 0, const bool two_outputs = false,
                                 std::shared_ptr<HostPlanProbe> probe = nullptr)
        : fixed_batch_(fixed_batch)
        , two_outputs_(two_outputs)
        , probe_(std::move(probe))
    {
        const int64_t batch_dim = fixed_batch_ > 0 ? static_cast<int64_t>(fixed_batch_) : int64_t{-1};
        input_infos_.push_back(
            {"image",
             {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST,
              irt::Shape{batch_dim, 3, 2, 2}},
             irt::TensorIOMode::Input});
        output_infos_.push_back(
            {"output",
             {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST,
              irt::Shape{batch_dim, 3, 2, 2}},
             irt::TensorIOMode::Output});
        if (two_outputs_)
        {
            output_infos_.push_back(
                {"aux_drop",
                 {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST,
                  irt::Shape{batch_dim, 3, 2, 2}},
                 irt::TensorIOMode::Output});
        }
    }

    std::vector<irt::TensorInfo> &declaredOutputs() { return output_infos_; }

    std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override
    {
        return std::make_unique<FakeHostSession>(fixed_batch_, two_outputs_, probe_);
    }

    void executeSession(irt::ITensorRuntimeSession &session, std::span<const irt::BufferView> buffers,
                        irt::ExecuteOptions options) const override
    {
        std::vector<irt::TensorInfo> runtime_inputs  = input_infos_;
        std::vector<irt::TensorInfo> runtime_outputs = output_infos_;
        for (auto &info : runtime_inputs)
        {
            info.desc.shape = session.tensorShape(info.name);
        }
        for (auto &info : runtime_outputs)
        {
            info.desc.shape = session.tensorShape(info.name);
        }
        auto normalized = irt::normalizeExecutionBuffers(buffers, runtime_inputs, runtime_outputs);
        session.execute(normalized, options);
    }

    std::vector<irt::TensorInfo> inputs() const override { return input_infos_; }

    std::vector<irt::TensorInfo> outputs() const override { return output_infos_; }

    irt::ExecutionCapabilities capabilities() const noexcept override
    {
        return {.supports_dynamic_batch   = (fixed_batch_ == 0),
                .supports_feature_outputs = false,
                .fixed_batch_size         = fixed_batch_};
    }

private:
    int                            fixed_batch_{0};
    bool                           two_outputs_{false};
    std::shared_ptr<HostPlanProbe> probe_;
    std::vector<irt::TensorInfo>   input_infos_;
    std::vector<irt::TensorInfo>   output_infos_;
};

std::shared_ptr<const PipelinePlan> makeHostPipeline(const bool explicit_rename = false)
{
    auto registry = std::make_shared<irt::engine::OperatorRegistry>();
    irt::engine::registerBuiltinOperators(*registry);

    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    const irt::engine::TensorDesc host{TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3};
    irt::engine::PipelineBuilder  builder;
    builder.addTensor("image_host", host)
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, irt::engine::CpuImageToTensorOptions{spec}})
        .bindModelInput("image_host", "image");
    if (explicit_rename)
    {
        builder.addModelOutput("output", "renamed_out");
    }
    return builder.build(std::move(registry));
}

EngineConfig makeHostEngineConfig()
{
    EngineConfig config;
    config.model_name              = "injected_host_engine";
    config.runtime                 = irt::model::ModelRuntime::parse("onnxruntime:cpu");
    config.preprocess.input_width  = 2;
    config.preprocess.input_height = 2;
    config.min_batch_size          = 1;
    config.opt_batch_size          = 2;
    config.max_batch_size          = 4;
    config.execution_slots         = 1;
    config.cpu_preprocess_workers  = 1;
    config.cpu_postprocess_workers = 1;
    return config;
}

#if INFERRT_BUILD_ONNX || INFERRT_BUILD_OPENVINO
TEST(ModelRuntimePlanTest, ExecutesSampleOnnxThroughAvailableCpuBackends)
{
    using namespace irt::engine;
    const auto graph = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()
                       / "samples/model/onnx/resnet50.onnx";
    if (!std::filesystem::exists(graph)) GTEST_SKIP() << "Missing sample graph: " << graph.string();
    auto run = [&](const char *runtime, bool gpu = false)
    {
        EngineConfig config;
        config.model_name = "onnx";
        config.engine_file = graph;
        config.preprocess.input_width = config.preprocess.input_height = 224;
        config.runtime = irt::model::ModelRuntime::parse(runtime);
        config.execution_slots = 2;
        if (gpu)
        {
            config.preprocess.backend          = irt::PreprocessBackend::CUDA;
            config.preprocess.max_source_width = config.preprocess.max_source_height = 224;
        }
        auto engine = InferenceEngine::create(config, makeImagePipeline(config.preprocessSpec(), MemoryKind::HOST));
        engine->start();
        cv::Mat image(config.preprocess.input_height, config.preprocess.input_width, CV_8UC3, cv::Scalar::all(42));
        auto first = engine->submit(image);
        auto second = engine->submit(image);
        auto values = first.get().outputs.at("output");
        EXPECT_EQ(values.size(), 1000u);
        EXPECT_EQ(values, second.get().outputs.at("output"));
        if (gpu)
        {
            EXPECT_GT(engine->metrics().device_arena_bytes, 0u);
            EXPECT_EQ(engine->metrics().d2h_bytes, 2u * 224 * 224 * 3 * sizeof(float));
        }
        else
            EXPECT_EQ(engine->metrics().device_arena_bytes, 0u);
        return values;
    };
#    if INFERRT_BUILD_ONNX
    const auto ort = run("onnxruntime:cpu");
    const auto cuda_ort = run("onnxruntime:cpu", true);
    ASSERT_EQ(ort.size(), cuda_ort.size());
    for (size_t i = 0; i < ort.size(); ++i) EXPECT_NEAR(ort[i], cuda_ort[i], 1e-4f);
#    endif
#    if INFERRT_BUILD_OPENVINO
    const auto ov = run("openvino:cpu");
    const auto cuda_ov = run("openvino:cpu", true);
    ASSERT_EQ(ov.size(), cuda_ov.size());
    for (size_t i = 0; i < ov.size(); ++i) EXPECT_NEAR(ov[i], cuda_ov[i], 1e-4f);
#    endif
#    if INFERRT_BUILD_ONNX && INFERRT_BUILD_OPENVINO
    ASSERT_EQ(ort.size(), ov.size());
    for (size_t i = 0; i < ort.size(); ++i) EXPECT_NEAR(ort[i], ov[i], 0.02f);
#endif
}
#endif

TEST(ModelRuntimePlanTest, SupportsDynamicNegativeBatchForNonTensorRtBackends)
{
    RuntimeBackendFactoryGuard guard(&hostContractBackendFactory);

    for (const char *runtime_spec : {"onnxruntime:cpu", "openvino:cpu"})
    {
        auto config    = makeRuntimePlanConfig(1, 2, 4);
        config.runtime = irt::model::ModelRuntime::parse(runtime_spec);

        const auto plan = irt::engine::priv::CreateEngineRuntimePlan(config, 0, nullptr);
        ASSERT_NE(plan, nullptr);
        EXPECT_TRUE(plan->capabilities().supports_dynamic_batch);
        EXPECT_EQ(plan->capabilities().fixed_batch_size, 0);
        ASSERT_EQ(plan->inputs().size(), 1U);
        EXPECT_EQ(plan->inputs().front().desc.memory_kind, irt::MemoryKind::HOST);
    }
}

TEST(InjectedHostPlanTest, RunsDynamicBatchAndExplicitOnlyEndToEndWithoutGpu)
{
    auto config     = makeHostEngineConfig();
    config.max_wait = std::chrono::milliseconds(15);
    auto plan       = std::make_shared<FakeHostRuntimePlan>(/*fixed_batch=*/0, /*two_outputs=*/true);

    // Note: config.engine_file is intentionally empty when injecting an external IExecutionPlan.
    auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(/*explicit_rename=*/true), plan);
    ASSERT_NO_THROW(engine->start());
    EXPECT_EQ(engine->metrics().device_arena_bytes, 0U);

    std::vector<std::future<irt::engine::InferenceResult>> futures;
    for (int i = 0; i < 4; ++i)
    {
        futures.push_back(engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(10 + i, 20 + i, 30 + i))));
    }

    for (int i = 0; i < 4; ++i)
    {
        const auto res = futures[static_cast<size_t>(i)].get();
        EXPECT_FALSE(res.outputs.contains("output"));
        EXPECT_FALSE(res.outputs.contains("aux_drop"));
        ASSERT_TRUE(res.outputs.contains("renamed_out"));
        ASSERT_EQ(res.outputs.at("renamed_out").size(), 12U);
        // BGR -> RGB: first plane is R = 30 + i.
        EXPECT_NEAR(res.outputs.at("renamed_out").front(), static_cast<float>(30 + i) / 255.0F, 1e-5F);
    }

    engine->shutdown();
    const auto metrics = engine->metrics();
    EXPECT_EQ(metrics.device_arena_bytes, 0U);
    EXPECT_EQ(metrics.thread_count, 0U);
    EXPECT_EQ(metrics.joinable_thread_count, 0U);
    EXPECT_EQ(metrics.inflight_batches, 0U);
    EXPECT_EQ(metrics.active_requests, 0U);
}

TEST(InjectedHostPlanTest, ExecutesMultipleHostSlotsConcurrently)
{
    auto probe             = std::make_shared<HostPlanProbe>();
    probe->target_parallel = 2;
    auto plan              = std::make_shared<FakeHostRuntimePlan>(/*fixed_batch=*/0, /*two_outputs=*/false, probe);

    auto config                    = makeHostEngineConfig();
    config.min_batch_size          = 1;
    config.opt_batch_size          = 1;
    config.max_batch_size          = 1;
    config.execution_slots         = 4;
    config.cpu_preprocess_workers  = 2;
    config.cpu_postprocess_workers = 2;

    auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(), plan);
    ASSERT_NO_THROW(engine->start());
    // 2 prepare + 2 postprocess + 4 host slot workers + 1 scheduler = 9 threads.
    EXPECT_EQ(engine->metrics().thread_count, 9U);

    std::vector<std::future<irt::engine::InferenceResult>> futures;
    for (int i = 0; i < 4; ++i)
    {
        futures.push_back(engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 40 + i))));
    }
    for (int i = 0; i < 4; ++i)
    {
        const auto res = futures[static_cast<size_t>(i)].get();
        ASSERT_TRUE(res.outputs.contains("output"));
        EXPECT_NEAR(res.outputs.at("output").front(), static_cast<float>(40 + i) / 255.0F, 1e-5F);
    }

    EXPECT_GE(probe->max_active, 2);
    EXPECT_EQ(probe->executions.load(), 4);

    engine->shutdown();
    EXPECT_EQ(engine->metrics().thread_count, 0U);
    EXPECT_EQ(engine->metrics().joinable_thread_count, 0U);
}

TEST(InjectedHostPlanTest, PadsStaticBatchOnHostDomainAndMaterializesOnlyValidRequests)
{
    auto probe = std::make_shared<HostPlanProbe>();
    auto plan  = std::make_shared<FakeHostRuntimePlan>(/*fixed_batch=*/2, /*two_outputs=*/false, probe);

    auto config                = makeHostEngineConfig();
    config.min_batch_size      = 1;
    config.opt_batch_size      = 2;
    config.max_batch_size      = 2;
    config.max_wait            = std::chrono::milliseconds(5);
    config.static_batch_policy = irt::engine::StaticBatchPolicy::Pad;

    auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(), plan);
    ASSERT_NO_THROW(engine->start());

    const auto res = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(12, 34, 56))).get();
    ASSERT_TRUE(res.outputs.contains("output"));
    EXPECT_NEAR(res.outputs.at("output").front(), 56.0F / 255.0F, 1e-5F);
    EXPECT_EQ(probe->last_batch_size.load(), 2);
    EXPECT_TRUE(probe->padded_tail_all_zero.load());

    engine->shutdown();
    EXPECT_EQ(engine->metrics().thread_count, 0U);
    EXPECT_EQ(engine->metrics().joinable_thread_count, 0U);
}

TEST(InjectedHostPlanTest, OutputOrderIsLocalToEachDevice)
{
    auto config = makeHostEngineConfig();
    config.device_ids = {0, 1};
    config.execution_slots = 2;
    config.opt_batch_size = config.max_batch_size = 1;
    auto probe = std::make_shared<HostPlanProbe>();
    probe->target_parallel = 2;
    auto first = std::make_shared<FakeHostRuntimePlan>(0, true, probe);
    auto second = std::make_shared<FakeHostRuntimePlan>(0, true, probe);
    auto &ports = second->declaredOutputs();
    std::swap(ports[0], ports[1]);
    std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> plans{{0, first}, {1, second}};
    auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(), std::move(plans));
    engine->start();
    auto a = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(51)));
    auto b = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(102)));
    const auto left = a.get();
    const auto right = b.get();
    engine->shutdown();
    EXPECT_EQ(probe->max_active, 2);
    EXPECT_NEAR(left.outputs.at("output").front(), 0.2F, 1e-5F);
    EXPECT_NEAR(left.outputs.at("aux_drop").front(), 0.4F, 1e-5F);
    EXPECT_NEAR(right.outputs.at("output").front(), 0.4F, 1e-5F);
    EXPECT_NEAR(right.outputs.at("aux_drop").front(), 0.8F, 1e-5F);
}

TEST(InjectedHostPlanTest, RejectsDivergentOutputContractsBeforeDispatch)
{
    auto config = makeHostEngineConfig();
    config.device_ids = {0, 1};
    config.execution_slots = 2;
    const auto verify = [&](auto change) {
        auto first = std::make_shared<FakeHostRuntimePlan>(0, true);
        auto second = std::make_shared<FakeHostRuntimePlan>(0, true);
        change(second->declaredOutputs());
        std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> plans{{0, first}, {1, second}};
        auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(), std::move(plans));
        EXPECT_THROW(engine->start(), irt::Exception);
        engine->shutdown();
        EXPECT_EQ(engine->metrics().thread_count, 0U);
    };
    verify([](auto &ports) { ports.back().desc.shape[3] = 32; });
    verify([](auto &ports) { ports.back().desc.data_type = irt::TensorDataType::F16; });
    verify([](auto &ports) { ports.back().desc.layout = irt::TensorLayout::NCHW; });
    verify([](auto &ports) { ports.back().name = ports.front().name; });
    verify([](auto &ports) { ports.pop_back(); });
}

TEST(InjectedHostPlanTest, SupportsMultiDevicePlanMapAndRejectsInvalidInjectionContracts)
{
    // 1. Valid multi-device plan map injection.
    {
        auto probe0 = std::make_shared<HostPlanProbe>();
        auto probe1 = std::make_shared<HostPlanProbe>();
        std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> plans{
            {0, std::make_shared<FakeHostRuntimePlan>(0, false, probe0)},
            {1, std::make_shared<FakeHostRuntimePlan>(0, false, probe1)},
        };
        auto config            = makeHostEngineConfig();
        config.device_ids      = {0, 1};
        config.execution_slots = 2;
        config.min_batch_size  = 1;
        config.opt_batch_size  = 1;
        config.max_batch_size  = 1;

        auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(), std::move(plans));
        ASSERT_NO_THROW(engine->start());
        const auto res = engine->submit(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 99))).get();
        ASSERT_TRUE(res.outputs.contains("output"));
        EXPECT_NEAR(res.outputs.at("output").front(), 99.0F / 255.0F, 1e-5F);
        EXPECT_EQ(probe0->executions.load() + probe1->executions.load(), 1);
        engine->shutdown();
        EXPECT_EQ(engine->metrics().thread_count, 0U);
    }

    // 2. Null single plan or empty plan map throws at construction.
    {
        std::shared_ptr<irt::IExecutionPlan> null_plan;
        EXPECT_THROW((void)irt::engine::InferenceEngine::create(makeHostEngineConfig(), makeHostPipeline(), null_plan),
                     irt::Exception);
        std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> empty_map;
        EXPECT_THROW((void)irt::engine::InferenceEngine::create(makeHostEngineConfig(), makeHostPipeline(),
                                                                std::move(empty_map)),
                     irt::Exception);
    }

    // 3. Single injected plan with multiple device_ids fails start cleanly.
    {
        auto config       = makeHostEngineConfig();
        config.device_ids = {0, 1};
        auto engine       = irt::engine::InferenceEngine::create(config, makeHostPipeline(),
                                                           std::make_shared<FakeHostRuntimePlan>());
        EXPECT_THROW(engine->start(), irt::Exception);
        EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);
        EXPECT_EQ(engine->metrics().thread_count, 0U);
    }

    // 4. Plan map missing a configured device_id fails start cleanly.
    {
        auto config       = makeHostEngineConfig();
        config.device_ids = {0, 1};
        std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> plans{
            {0, std::make_shared<FakeHostRuntimePlan>()},
        };
        auto engine = irt::engine::InferenceEngine::create(config, makeHostPipeline(), std::move(plans));
        EXPECT_THROW(engine->start(), irt::Exception);
        EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);
    }

    // 5. Host execution plan paired with CUDA pipeline stage (cuda.upload) fails start cleanly.
    {
        auto config = makeHostEngineConfig();
        auto engine = irt::engine::InferenceEngine::create(config, makePipeline(),
                                                           std::make_shared<FakeHostRuntimePlan>());
        EXPECT_THROW(engine->start(), irt::Exception);
        EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);
        EXPECT_EQ(engine->metrics().slot_count, 0U);
        EXPECT_EQ(engine->metrics().thread_count, 0U);
        EXPECT_EQ(engine->metrics().joinable_thread_count, 0U);
    }
}

class TypedMultiRankHostSession final : public irt::ITensorRuntimeSession
{
public:
    explicit TypedMultiRankHostSession(const bool include_non_batched_static_output = false)
        : include_non_batched_static_output_(include_non_batched_static_output)
    {
    }

    irt::Shape tensorShape(const std::string &name) const override
    {
        if (name == "image")
        {
            return irt::Shape{batch_, 3, 2, 2};
        }
        if (name == "point_coords")
        {
            return irt::Shape{batch_, 2, 2};
        }
        if (name == "point_labels")
        {
            return irt::Shape{batch_, 2};
        }
        if (name == "flags")
        {
            return irt::Shape{batch_};
        }
        if (name == "scores")
        {
            return irt::Shape{batch_, 2};
        }
        if (name == "indices")
        {
            return irt::Shape{batch_, 2};
        }
        if (name == "mask_f16")
        {
            return irt::Shape{batch_, 2, 2};
        }
        if (name == "valid_flag")
        {
            return irt::Shape{batch_};
        }
        if (include_non_batched_static_output_ && name == "static_table")
        {
            return irt::Shape{5, 2};
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown typed session tensor: %s", name.c_str());
    }

    irt::TensorDataType tensorDataType(const std::string &name) const override
    {
        if (name == "image" || name == "point_coords" || name == "scores")
        {
            return irt::TensorDataType::F32;
        }
        if (name == "point_labels" || name == "static_table")
        {
            return irt::TensorDataType::I32;
        }
        if (name == "indices")
        {
            return irt::TensorDataType::I64;
        }
        if (name == "mask_f16")
        {
            return irt::TensorDataType::F16;
        }
        if (name == "flags" || name == "valid_flag")
        {
            return irt::TensorDataType::Bool;
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown typed session dtype: %s", name.c_str());
    }

    void setTensorShape(const std::string &name, const irt::Shape &shape) override
    {
        if (shape.empty() || shape[0] <= 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid shape for %s", name.c_str());
        }
        batch_ = shape[0];
    }

    void execute(std::span<const irt::BufferView> buffers, irt::ExecuteOptions options) override
    {
        (void)options;
        // Canonical order: image, point_coords, point_labels, flags | scores, indices, mask_f16, valid_flag [, static_table]
        const auto *coords = static_cast<const float *>(buffers[1].data);
        const auto *labels = static_cast<const int32_t *>(buffers[2].data);
        const auto *flags  = static_cast<const uint8_t *>(buffers[3].data);

        auto *scores     = static_cast<float *>(buffers[4].data);
        auto *indices    = static_cast<int64_t *>(buffers[5].data);
        auto *mask_f16   = static_cast<uint16_t *>(buffers[6].data);
        auto *valid_flag = static_cast<uint8_t *>(buffers[7].data);

        for (int64_t b = 0; b < batch_; ++b)
        {
            scores[b * 2 + 0]     = coords[b * 4 + 0] + coords[b * 4 + 1];
            scores[b * 2 + 1]     = coords[b * 4 + 2] + coords[b * 4 + 3];
            indices[b * 2 + 0]    = static_cast<int64_t>(labels[b * 2 + 0]) * 10LL;
            indices[b * 2 + 1]    = static_cast<int64_t>(labels[b * 2 + 1]) * 10LL;
            mask_f16[b * 4 + 0]   = static_cast<uint16_t>(0x3C00U + static_cast<uint16_t>(b));
            mask_f16[b * 4 + 1]   = static_cast<uint16_t>(0x3C01U + static_cast<uint16_t>(b));
            mask_f16[b * 4 + 2]   = static_cast<uint16_t>(0x3C02U + static_cast<uint16_t>(b));
            mask_f16[b * 4 + 3]   = static_cast<uint16_t>(0x3C03U + static_cast<uint16_t>(b));
            valid_flag[b]         = flags[b] ? 0U : 1U;
        }
        if (include_non_batched_static_output_)
        {
            auto *table = static_cast<int32_t *>(buffers[8].data);
            for (int32_t i = 0; i < 10; ++i)
            {
                table[i] = 100 + i;
            }
        }
    }

private:
    bool    include_non_batched_static_output_{false};
    int64_t batch_{1};
};

class TypedMultiRankHostPlan final : public irt::IExecutionPlan
{
public:
    explicit TypedMultiRankHostPlan(const bool include_non_batched_static_output = false)
        : include_non_batched_static_output_(include_non_batched_static_output)
    {
        input_infos_ = {
            {"image",
             {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1, 3, 2, 2}},
             irt::TensorIOMode::Input},
            {"point_coords",
             {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1, 2, 2}},
             irt::TensorIOMode::Input},
            {"point_labels",
             {irt::TensorDataType::I32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1, 2}},
             irt::TensorIOMode::Input},
            {"flags",
             {irt::TensorDataType::Bool, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1}},
             irt::TensorIOMode::Input},
        };
        output_infos_ = {
            {"scores",
             {irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1, 2}},
             irt::TensorIOMode::Output},
            {"indices",
             {irt::TensorDataType::I64, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1, 2}},
             irt::TensorIOMode::Output},
            {"mask_f16",
             {irt::TensorDataType::F16, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1, 2, 2}},
             irt::TensorIOMode::Output},
            {"valid_flag",
             {irt::TensorDataType::Bool, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{-1}},
             irt::TensorIOMode::Output},
        };
        if (include_non_batched_static_output_)
        {
            output_infos_.push_back(
                {"static_table",
                 {irt::TensorDataType::I32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST, irt::Shape{5, 2}},
                 irt::TensorIOMode::Output});
        }
    }

    std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override
    {
        return std::make_unique<TypedMultiRankHostSession>(include_non_batched_static_output_);
    }

    void executeSession(irt::ITensorRuntimeSession &session, std::span<const irt::BufferView> buffers,
                        irt::ExecuteOptions options) const override
    {
        auto runtime_inputs  = input_infos_;
        auto runtime_outputs = output_infos_;
        for (auto &info : runtime_inputs)
        {
            info.desc.shape = session.tensorShape(info.name);
        }
        for (auto &info : runtime_outputs)
        {
            info.desc.shape = session.tensorShape(info.name);
        }
        auto normalized = irt::normalizeExecutionBuffers(buffers, runtime_inputs, runtime_outputs);
        session.execute(normalized, options);
    }

    std::vector<irt::TensorInfo> inputs() const override { return input_infos_; }
    std::vector<irt::TensorInfo> outputs() const override { return output_infos_; }

    irt::ExecutionCapabilities capabilities() const noexcept override
    {
        return {.supports_dynamic_batch = true, .supports_feature_outputs = false, .fixed_batch_size = 0};
    }

private:
    bool                         include_non_batched_static_output_{false};
    std::vector<irt::TensorInfo> input_infos_;
    std::vector<irt::TensorInfo> output_infos_;
};

std::shared_ptr<const PipelinePlan> makeTypedMultiRankPipeline(const bool leading_one_label_shape = false,
                                                               const bool add_cpu_post            = false)
{
    using namespace irt::engine;

    class InspectTypedModelOutputPost final : public IOperator
    {
    public:
        OperatorContract contract() const override
        {
            return {ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0};
        }

        void execute(OperatorContext &context) override
        {
            const auto &view = context.tensors.at("model.indices");
            if (view.desc.data_type != TensorDataType::I64 || view.desc.shape != irt::Shape{2})
            {
                throw irt::Exception(irt::Status::ERROR_INTERNAL, "model.indices lost its I64 dtype or {2} shape");
            }
            const auto *ids = static_cast<const int64_t *>(view.dataForRequest(context.request_index));
            if (context.typed_results != nullptr)
            {
                context.typed_results->emplace(
                    "sum_u8",
                    irt::HostTensor::fromVector<uint8_t>(
                        irt::Shape{1}, {static_cast<uint8_t>(ids[0] + ids[1])}));
            }
        }
    };

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);
    if (add_cpu_post)
    {
        registry->registerCreator(
            "test.inspect_typed_post",
            OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_POSTPROCESS, 1, 0, false, true, 0},
            [](const NodeConfig &) { return std::make_unique<InspectTypedModelOutputPost>(); });
    }

    irt::PreprocessSpec spec;
    spec.input_width    = 2;
    spec.input_height   = 2;
    spec.input_channels = 3;
    spec.mean           = {0.0F, 0.0F, 0.0F};
    spec.stddev         = {1.0F, 1.0F, 1.0F};

    const irt::Shape label_shape = leading_one_label_shape ? irt::Shape{1, 2} : irt::Shape{2};
    PipelineBuilder  builder;
    builder
        .addTensor("image_host", {TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, 2, 2, 3})
        .addTensor("coords_host", {TensorDataType::F32, TensorLayout::Opaque, MemoryKind::HOST, irt::Shape{2, 2}})
        .addTensor("labels_host", {TensorDataType::I32, TensorLayout::Opaque, MemoryKind::HOST, label_shape})
        .addTensor("flags_host", {TensorDataType::Bool, TensorLayout::Opaque, MemoryKind::HOST, irt::Shape{1}})
        .addNode("cpu.image_to_tensor", {{}, {"image_host"}, CpuImageToTensorOptions{spec}})
        .addNode("cpu.copy_typed_tensor", {{}, {"coords_host"}, CpuCopyTypedTensorOptions{"point_coords"}})
        .addNode("cpu.copy_typed_tensor", {{}, {"labels_host"}, CpuCopyTypedTensorOptions{"point_labels"}})
        .addNode("cpu.copy_typed_tensor", {{}, {"flags_host"}, CpuCopyTypedTensorOptions{"flags"}})
        .bindModelInput("image_host", "image")
        .bindModelInput("coords_host", "point_coords")
        .bindModelInput("labels_host", "point_labels")
        .bindModelInput("flags_host", "flags");
    if (add_cpu_post)
    {
        builder.addNode("test.inspect_typed_post", {{"model.indices"}, {}, {}});
    }
    return builder.build(std::move(registry));
}

TEST(TypedMultiRankPlanTest, RunsMixedDtypesAndArbitraryRankIOEndToEnd)
{
    auto config           = makeHostEngineConfig();
    config.min_batch_size = 1;
    config.opt_batch_size = 2;
    config.max_batch_size = 2;
    config.max_wait       = std::chrono::milliseconds(15);

    auto plan   = std::make_shared<TypedMultiRankHostPlan>(false);
    auto engine = irt::engine::InferenceEngine::create(config, makeTypedMultiRankPipeline(false, true), plan);
    ASSERT_NO_THROW(engine->start());

    irt::engine::TypedTensorInputMap inputs0;
    inputs0.emplace("point_coords", irt::HostTensor::fromVector<float>(irt::Shape{2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}));
    inputs0.emplace("point_labels", irt::HostTensor::fromVector<int32_t>(irt::Shape{2}, {2, 3}));
    inputs0.emplace("flags", irt::HostTensor::fromVector<bool>(irt::Shape{1}, {true}));

    irt::engine::TypedTensorInputMap inputs1;
    inputs1.emplace("point_coords", irt::HostTensor::fromVector<float>(irt::Shape{2, 2}, {5.0F, 6.0F, 7.0F, 8.0F}));
    inputs1.emplace("point_labels", irt::HostTensor::fromVector<int32_t>(irt::Shape{2}, {4, 5}));
    inputs1.emplace("flags", irt::HostTensor::fromVector<bool>(irt::Shape{1}, {false}));

    auto h0 = engine->submitTyped(cv::Mat(2, 2, CV_8UC3, cv::Scalar(1, 2, 3)), std::move(inputs0));
    auto h1 = engine->submitTyped(cv::Mat(2, 2, CV_8UC3, cv::Scalar(4, 5, 6)), std::move(inputs1));

    const auto r0 = std::move(h0).takeFuture().get();
    const auto r1 = std::move(h1).takeFuture().get();

    // F32 output goes to outputs only (no duplicate copy in tensors).
    ASSERT_TRUE(r0.outputs.contains("scores"));
    EXPECT_FALSE(r0.tensors.contains("scores"));
    EXPECT_EQ(r0.outputs.at("scores"), (std::vector<float>{3.0F, 7.0F}));
    EXPECT_EQ(r1.outputs.at("scores"), (std::vector<float>{11.0F, 15.0F}));

    // Non-F32 outputs go to tensors only with exact dtype and per-request shape.
    EXPECT_FALSE(r0.outputs.contains("indices"));
    EXPECT_FALSE(r0.outputs.contains("mask_f16"));
    EXPECT_FALSE(r0.outputs.contains("valid_flag"));

    ASSERT_TRUE(r0.tensors.contains("indices"));
    EXPECT_EQ(r0.tensors.at("indices").shape(), (irt::Shape{2}));
    EXPECT_EQ(r0.tensors.at("indices").asSpan<int64_t>()[0], 20LL);
    EXPECT_EQ(r0.tensors.at("indices").asSpan<int64_t>()[1], 30LL);
    EXPECT_EQ(r1.tensors.at("indices").asSpan<int64_t>()[0], 40LL);
    EXPECT_EQ(r1.tensors.at("indices").asSpan<int64_t>()[1], 50LL);

    ASSERT_TRUE(r0.tensors.contains("mask_f16"));
    EXPECT_EQ(r0.tensors.at("mask_f16").dataType(), irt::TensorDataType::F16);
    EXPECT_EQ(r0.tensors.at("mask_f16").shape(), (irt::Shape{2, 2}));
    EXPECT_EQ(r0.tensors.at("mask_f16").asSpan<uint16_t>()[0], 0x3C00U);

    ASSERT_TRUE(r0.tensors.contains("valid_flag"));
    EXPECT_EQ(r0.tensors.at("valid_flag").dataType(), irt::TensorDataType::Bool);
    EXPECT_EQ(r0.tensors.at("valid_flag").shape(), (irt::Shape{1}));
    EXPECT_FALSE(r0.tensors.at("valid_flag").asSpan<bool>()[0]);
    EXPECT_TRUE(r1.tensors.at("valid_flag").asSpan<bool>()[0]);

    // CPU postprocess verified model.indices dtype/shape and wrote typed U8 output.
    ASSERT_TRUE(r0.tensors.contains("sum_u8"));
    EXPECT_EQ(r0.tensors.at("sum_u8").asSpan<uint8_t>()[0], 50U);
    EXPECT_EQ(r1.tensors.at("sum_u8").asSpan<uint8_t>()[0], 90U);

    engine->shutdown();
}

TEST(TypedMultiRankPlanTest, SupportsLeadingOneMatchingRankInputAcrossDynamicBatches)
{
    auto config           = makeHostEngineConfig();
    config.min_batch_size = 1;
    config.opt_batch_size = 2;
    config.max_batch_size = 2;
    config.max_wait       = std::chrono::milliseconds(15);

    auto plan   = std::make_shared<TypedMultiRankHostPlan>(false);
    auto engine = irt::engine::InferenceEngine::create(config, makeTypedMultiRankPipeline(true, false), plan);
    ASSERT_NO_THROW(engine->start());

    auto make_inputs = [](const int32_t a, const int32_t b)
    {
        irt::engine::TypedTensorInputMap m;
        m.emplace("point_coords", irt::HostTensor::fromVector<float>(irt::Shape{2, 2}, {1.0F, 1.0F, 1.0F, 1.0F}));
        m.emplace("point_labels", irt::HostTensor::fromVector<int32_t>(irt::Shape{1, 2}, {a, b}));
        m.emplace("flags", irt::HostTensor::fromVector<bool>(irt::Shape{1}, {false}));
        return m;
    };

    auto h0 = engine->submitTyped(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 0)), make_inputs(3, 4));
    auto h1 = engine->submitTyped(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 0)), make_inputs(7, 8));
    const auto r0 = std::move(h0).takeFuture().get();
    const auto r1 = std::move(h1).takeFuture().get();

    EXPECT_EQ(r0.tensors.at("indices").asSpan<int64_t>()[0], 30LL);
    EXPECT_EQ(r1.tensors.at("indices").asSpan<int64_t>()[1], 80LL);
    engine->shutdown();
}

TEST(TypedMultiRankPlanTest, PreservesStaticNonBatchedOutputAtBatchOneAndRejectsBatchGreaterThanOne)
{
    // 1. batch == 1 succeeds and preserves full static {5, 2} shape.
    {
        auto config           = makeHostEngineConfig();
        config.min_batch_size = 1;
        config.opt_batch_size = 1;
        config.max_batch_size = 1;

        auto plan   = std::make_shared<TypedMultiRankHostPlan>(true);
        auto engine = irt::engine::InferenceEngine::create(config, makeTypedMultiRankPipeline(false, false), plan);
        ASSERT_NO_THROW(engine->start());

        irt::engine::TypedTensorInputMap inputs;
        inputs.emplace("point_coords", irt::HostTensor::fromVector<float>(irt::Shape{2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}));
        inputs.emplace("point_labels", irt::HostTensor::fromVector<int32_t>(irt::Shape{2}, {1, 2}));
        inputs.emplace("flags", irt::HostTensor::fromVector<bool>(irt::Shape{1}, {false}));

        const auto res = engine->submitTyped(cv::Mat(2, 2, CV_8UC3, cv::Scalar(0, 0, 0)), std::move(inputs))
                             .takeFuture()
                             .get();
        ASSERT_TRUE(res.tensors.contains("static_table"));
        EXPECT_EQ(res.tensors.at("static_table").shape(), (irt::Shape{5, 2}));
        EXPECT_EQ(res.tensors.at("static_table").asSpan<int32_t>()[0], 100);
        EXPECT_EQ(res.tensors.at("static_table").asSpan<int32_t>()[9], 109);
        engine->shutdown();
    }

    // 2. max_batch_size == 2 fails start cleanly because static_table's leading dim (5) != capacity_batch (2).
    {
        auto config           = makeHostEngineConfig();
        config.min_batch_size = 1;
        config.opt_batch_size = 2;
        config.max_batch_size = 2;

        auto plan   = std::make_shared<TypedMultiRankHostPlan>(true);
        auto engine = irt::engine::InferenceEngine::create(config, makeTypedMultiRankPipeline(false, false), plan);
        EXPECT_THROW(engine->start(), irt::Exception);
        EXPECT_EQ(engine->state(), irt::engine::EngineState::Failed);
    }
}

} // namespace
