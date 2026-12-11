#include "../../samples/engine/engine_basic/EngineExample.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <any>
#include <filesystem>

namespace {

TEST(EngineSampleConfigTest, BackendNamesAcceptAsciiCase)
{
    EXPECT_EQ(irt::parsePreprocessBackend("GpU"), irt::PreprocessBackend::CUDA);
    EXPECT_EQ(irt::parsePreprocessBackend("CPU"), irt::PreprocessBackend::CPU);
    EXPECT_THROW((void)irt::parsePreprocessBackend("both"), irt::Exception);
}

TEST(EngineSampleConfigTest, DefaultsToPortableSingleBatch)
{
    const auto config = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0);

    EXPECT_EQ(config.min_batch_size, 1);
    EXPECT_EQ(config.opt_batch_size, 1);
    EXPECT_EQ(config.max_batch_size, 1);
}

TEST(EngineSampleConfigTest, PreservesExplicitDynamicBatchRange)
{
    const auto config = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0,
                                                        0, 1, 4, 8);

    EXPECT_EQ(config.min_batch_size, 1);
    EXPECT_EQ(config.opt_batch_size, 4);
    EXPECT_EQ(config.max_batch_size, 8);
}

TEST(EngineSampleConfigTest, MakePipelineBuildsCpuPathWithoutRequiringMaxSourceSize)
{
    const auto config = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0);
    const auto plan   = irt::sample::engine::makePipeline(config, cv::Size(0, 0), false);
    ASSERT_NE(plan, nullptr);

    ASSERT_EQ(plan->nodes().size(), 2U);
    EXPECT_EQ(plan->nodes()[0].type, "cpu.image_to_tensor");
    EXPECT_EQ(plan->nodes()[1].type, "cuda.upload");
    ASSERT_TRUE(plan->tensors().contains("host_input"));
    EXPECT_EQ(plan->tensors().at("host_input").width(), 224);
    EXPECT_EQ(plan->tensors().at("host_input").height(), 224);
}

TEST(EngineSampleConfigTest, MakePipelineBuildsDynamicCudaLetterboxAndHandlesChannelConversion)
{
    auto config = irt::sample::engine::makeConfig("yolov8n", std::filesystem::path("yolov8n.engine"), 0);
    {
        const auto plan = irt::sample::engine::makePipeline(config, cv::Size(1920, 1080), true);
        ASSERT_NE(plan, nullptr);

        EXPECT_EQ(plan->tensors().at("host_image").width(), 1920);
        EXPECT_EQ(plan->tensors().at("host_image").height(), 1080);
        EXPECT_EQ(plan->tensors().at("device_image").width(), 1920);
        EXPECT_EQ(plan->tensors().at("device_image").height(), 1080);

        const auto &options = std::any_cast<const irt::PreprocessSpec &>(plan->nodes().back().config.parameters);
        EXPECT_EQ(options.source_width, 0);
        EXPECT_EQ(options.max_source_width, 1920);
        EXPECT_FALSE(plan->tensors().contains("image_workspace"));
    }
    config.preprocess.src_color       = irt::ColorFormat::BGRA;
    config.preprocess.source_channels = 4;
    const auto plan                   = irt::sample::engine::makePipeline(config, cv::Size(1280, 720), true);
    EXPECT_GE(plan->nodes().back().config.device_scratch_bytes, size_t(1280 * 720 * 3));
}

TEST(EngineSampleConfigTest, MakePipelineBuildsDynamicCudaDirectResizeAndCenterCrop)
{
    auto config = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0);
    for (auto mode : {irt::PaddingMode::DirectResize, irt::PaddingMode::CenterCrop})
    {
        config.preprocess.padding_mode = mode;
        const auto plan                = irt::sample::engine::makePipeline(config, cv::Size(1280, 720), true);
        EXPECT_EQ(plan->tensors().at("model_input").width(), 224);
        EXPECT_EQ(plan->nodes().back().config.device_scratch_bytes, size_t(224 * 224 * 3));
    }
}

TEST(EngineSampleConfigTest, MakePipelineValidatesMaxSourceSizeArguments)
{
    const auto config = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0);

    // Mixed zero/non-zero or negative dimensions are rejected.
    EXPECT_THROW((void)irt::sample::engine::makePipeline(config, cv::Size(640, 0), true), irt::Exception);
    EXPECT_THROW((void)irt::sample::engine::makePipeline(config, cv::Size(0, 480), false), irt::Exception);
    EXPECT_THROW((void)irt::sample::engine::makePipeline(config, cv::Size(-1, 480), true), irt::Exception);

    // CUDA preprocessing with {0, 0} and no source/max_source in config is rejected.
    EXPECT_THROW((void)irt::sample::engine::makePipeline(config, cv::Size(0, 0), true), irt::Exception);
}

} // namespace
