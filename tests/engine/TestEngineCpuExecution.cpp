#include <gtest/gtest.h>
#include <inferrt/core/ExecutionContract.hpp>
#include <inferrt/core/HostTensor.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/EngineConfig.hpp>
#include <inferrt/engine/InferenceEngine.hpp>

#include <opencv2/core.hpp>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace {

class StubCpuPlan final : public irt::IExecutionPlan
{
public:
    explicit StubCpuPlan(int max_batch = 4)
        : max_batch_(max_batch)
    {
    }

    std::vector<irt::TensorInfo> inputs() const override
    {
        return {
            {
                "input",
                irt::TensorDesc(irt::TensorDataType::F32, irt::TensorLayout::NCHW, irt::MemoryKind::HOST,
                                irt::Shape{-1, 3, 4, 4}),
                irt::TensorIOMode::Input,
            },
        };
    }

    std::vector<irt::TensorInfo> outputs() const override
    {
        return {
            {
                "output",
                irt::TensorDesc(irt::TensorDataType::F32, irt::TensorLayout::NCHW, irt::MemoryKind::HOST,
                                irt::Shape{-1, 3}),
                irt::TensorIOMode::Output,
            },
        };
    }

    irt::ExecutionCapabilities capabilities() const override
    {
        irt::ExecutionCapabilities caps;
        caps.supports_dynamic_batch = true;
        return caps;
    }

    std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override
    {
        return std::make_unique<Session>(inputs(), outputs(), executed_batches_);
    }

    void executeSession(irt::ITensorRuntimeSession &session, std::span<const irt::BufferView> buffers,
                        irt::ExecuteOptions options) const override
    {
        session.execute(buffers, options);
    }

    int executedBatches() const noexcept
    {
        return executed_batches_.load(std::memory_order_acquire);
    }

private:
    class Session final : public irt::ITensorRuntimeSession
    {
    public:
        Session(std::vector<irt::TensorInfo> ins, std::vector<irt::TensorInfo> outs, std::atomic<int> &counter)
            : inputs_(std::move(ins))
            , outputs_(std::move(outs))
            , counter_(counter)
        {
        }

        irt::Shape tensorShape(const std::string &tensor_name) const override
        {
            if (tensor_name == "input")
                return input_shape_;
            if (tensor_name == "output")
                return {input_shape_.dims.front(), 3};
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown tensor");
        }

        irt::TensorDataType tensorDataType(const std::string &tensor_name) const override
        {
            (void)tensor_name;
            return irt::TensorDataType::F32;
        }

        void setTensorShape(const std::string &tensor_name, const irt::Shape &shape) override
        {
            if (tensor_name != "input")
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown input");
            input_shape_ = shape;
        }

        void execute(std::span<const irt::BufferView> buffers, irt::ExecuteOptions options) override
        {
            (void)options;
            const auto normalized = irt::normalizeExecutionBuffers(buffers, inputs_, outputs_);
            const auto &in        = normalized[0];
            const auto &out       = normalized[1];
            const size_t batch    = static_cast<size_t>(input_shape_.dims.front());
            const float *src      = static_cast<const float *>(in.data);
            float       *dst      = static_cast<float *>(out.data);
            constexpr size_t hw   = 16;
            for (size_t b = 0; b < batch; ++b)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    float sum = 0.0f;
                    for (size_t p = 0; p < hw; ++p)
                        sum += src[(b * 3 + c) * hw + p];
                    dst[b * 3 + c] = sum / static_cast<float>(hw);
                }
            }
            counter_.fetch_add(1, std::memory_order_relaxed);
        }

    private:
        std::vector<irt::TensorInfo> inputs_;
        std::vector<irt::TensorInfo> outputs_;
        irt::Shape                   input_shape_{1, 3, 4, 4};
        std::atomic<int>            &counter_;
    };

    int                      max_batch_;
    mutable std::atomic<int> executed_batches_{0};
};

struct TempFileGuard
{
    std::filesystem::path path;
    ~TempFileGuard()
    {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

} // namespace

TEST(EngineCpuExecutionTest, RunsHostDomainPipelineEndToEnd)
{
    irt::PreprocessSpec spec;
    spec.input_width  = 4;
    spec.input_height = 4;
    spec.src_color    = irt::ColorFormat::BGR;
    spec.dst_color    = irt::ColorFormat::RGB;
    spec.backend      = irt::PreprocessBackend::CPU;
    spec.padding_mode = irt::PaddingMode::DirectResize;
    spec.mean         = {0.0f, 0.0f, 0.0f};
    spec.stddev       = {1.0f, 1.0f, 1.0f};
    spec.scale        = 1.0f / 255.0f;

    irt::engine::EngineConfig config;
    config.model_name     = "cpu_stub";
    config.runtime        = irt::model::ModelRuntime::parse("onnxruntime:cpu");
    config.preprocess     = spec;
    config.min_batch_size = 1;
    config.opt_batch_size = 2;
    config.max_batch_size = 4;
    config.max_wait       = std::chrono::milliseconds(5);
    config.queue_capacity = 8;

    auto plan     = std::make_shared<StubCpuPlan>(4);
    auto pipeline = irt::engine::makeImagePipeline(spec, irt::MemoryKind::HOST);
    auto engine   = irt::engine::InferenceEngine::create(config, std::move(pipeline), plan);
    engine->start();

    // BGR pixel (10, 128, 255) -> RGB (255, 128, 10) scaled by 1/255.
    const cv::Mat frame(8, 8, CV_8UC3, cv::Scalar(10, 128, 255));
    auto          h1 = engine->submit(frame);
    auto          h2 = engine->submit(frame);

    const auto r1 = h1.get();
    const auto r2 = h2.get();

    ASSERT_TRUE(r1.outputs.contains("output"));
    ASSERT_TRUE(r2.outputs.contains("output"));
    ASSERT_EQ(r1.outputs.at("output").size(), 3U);
    EXPECT_NEAR(r1.outputs.at("output")[0], 1.0f, 1e-4f);
    EXPECT_NEAR(r1.outputs.at("output")[1], 128.0f / 255.0f, 1e-4f);
    EXPECT_NEAR(r1.outputs.at("output")[2], 10.0f / 255.0f, 1e-4f);
    EXPECT_EQ(r2.outputs.at("output"), r1.outputs.at("output"));

    const auto snap = engine->metrics();
    EXPECT_EQ(snap.completed_requests, 2U);
    EXPECT_GE(plan->executedBatches(), 1);
    engine->shutdown();
}

#if !INFERRT_ENABLE_CUDA
TEST(EngineCpuExecutionTest, RejectsCudaAndGpuExecutionWhenBuiltWithoutCuda)
{
    irt::engine::EngineConfig cfg;
    cfg.model_name              = "gpu_rejected";
    cfg.runtime                 = irt::model::ModelRuntime::parse("tensorrt:0");
    cfg.preprocess.input_width  = 32;
    cfg.preprocess.input_height = 32;
    try
    {
        cfg.validate(false);
        FAIL() << "Expected GPU runtime validation to fail without CUDA";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_NOT_IMPLEMENTED);
    }

    irt::PreprocessSpec cuda_spec;
    cuda_spec.input_width       = 32;
    cuda_spec.input_height      = 32;
    cuda_spec.max_source_width  = 64;
    cuda_spec.max_source_height = 64;
    cuda_spec.backend           = irt::PreprocessBackend::CUDA;
    try
    {
        (void)irt::engine::makeImagePipeline(cuda_spec, irt::MemoryKind::HOST);
        FAIL() << "Expected CUDA pipeline construction to fail without CUDA";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_NOT_IMPLEMENTED);
    }
}
#endif

TEST(EngineConfigStrictJsonTest, RejectsUnknownKeysAndAcceptsKnownSchema)
{
    const auto tmp = std::filesystem::temp_directory_path() / "inferrt_engine_strict_config_test.json";
    TempFileGuard guard{tmp};

    {
        std::ofstream out(tmp);
        out << R"({
            "model": {"name": "m", "engine": "m.onnx", "runtime": "onnxruntime:cpu"},
            "input": {"width": 32, "height": 32},
            "preprocess": {"backend": "cpu", "normalize": {"mean": [0, 0, 0], "stddev": [1, 1, 1]}},
            "batch": {"min": 1, "opt": 1, "max": 2},
            "runtime": {"execution_slots": 1, "queue_capacity": 4},
            "unknown_top_level": 123
        })";
    }
    EXPECT_THROW((void)irt::engine::EngineConfig::load(tmp), irt::Exception);

    {
        std::ofstream out(tmp);
        out << R"({
            "model": {"name": "m", "engine": "m.onnx", "runtime": "onnxruntime:cpu", "typo_key": true},
            "input": {"width": 32, "height": 32},
            "preprocess": {"backend": "cpu"},
            "batch": {"min": 1, "opt": 1, "max": 2}
        })";
    }
    EXPECT_THROW((void)irt::engine::EngineConfig::load(tmp), irt::Exception);

    {
        std::ofstream out(tmp);
        out << R"({
            "model": {"name": "m", "engine": "m.onnx", "runtime": "onnxruntime:cpu"},
            "input": {"width": 32, "height": 32},
            "preprocess": {"backend": "cpu", "normalize": {"mean": [0, 0, 0], "unknown_norm": 1}},
            "batch": {"min": 1, "opt": 1, "max": 2}
        })";
    }
    EXPECT_THROW((void)irt::engine::EngineConfig::load(tmp), irt::Exception);

    {
        std::ofstream out(tmp);
        out << R"({
            "model": {"name": "m", "engine": "m.onnx", "runtime": "onnxruntime:cpu"},
            "input": {"width": 32, "height": 32},
            "preprocess": {"backend": "cpu", "normalize": {"mean": [0, 0, 0], "stddev": [1, 1, 1]}},
            "batch": {"min": 1, "opt": 1, "max": 2},
            "runtime": {"execution_slots": 1, "queue_capacity": 4}
        })";
    }
    const auto loaded = irt::engine::EngineConfig::load(tmp);
    EXPECT_EQ(loaded.model_name, "m");
    EXPECT_EQ(loaded.max_batch_size, 2);
}
