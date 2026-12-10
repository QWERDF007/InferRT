#include "../../samples/engine/engine_basic/EngineExample.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <any>
#include <filesystem>

namespace {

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

        const auto letterbox_it = std::find_if(plan->nodes().begin(), plan->nodes().end(),
                                               [](const irt::engine::PipelinePlan::Node &node)
                                               { return node.type == "cvcuda.letterbox"; });
        ASSERT_NE(letterbox_it, plan->nodes().end());
        const auto &options = std::any_cast<const irt::engine::LetterBoxOptions &>(letterbox_it->config.parameters);
        EXPECT_EQ(options.preprocess.source_width, 0);
        EXPECT_EQ(options.preprocess.source_height, 0);
        EXPECT_EQ(options.preprocess.max_source_width, 1920);
        EXPECT_EQ(options.preprocess.max_source_height, 1080);
    }

    // Channel count mismatch (BGRA -> RGB) inserts cvcuda.cvt_color before cvcuda.letterbox.
    config.preprocess.src_color       = irt::ColorFormat::BGRA;
    config.preprocess.dst_color       = irt::ColorFormat::RGB;
    config.preprocess.source_channels = 4;
    config.preprocess.input_channels  = 3;
    {
        const auto plan = irt::sample::engine::makePipeline(config, cv::Size(1280, 720), true);
        ASSERT_NE(plan, nullptr);
        ASSERT_TRUE(plan->tensors().contains("converted_source"));
        EXPECT_EQ(plan->tensors().at("converted_source").width(), 1280);
        EXPECT_EQ(plan->tensors().at("converted_source").height(), 720);
        EXPECT_EQ(plan->tensors().at("converted_source").channels(), 3);

        const auto cvt_it = std::find_if(plan->nodes().begin(), plan->nodes().end(),
                                         [](const irt::engine::PipelinePlan::Node &node)
                                         { return node.type == "cvcuda.cvt_color"; });
        ASSERT_NE(cvt_it, plan->nodes().end());
    }
}

TEST(EngineSampleConfigTest, MakePipelineBuildsDynamicCudaDirectResizeAndCenterCrop)
{
    // 1. DirectResize with distinct src/dst color formats (BGR -> RGB).
    {
        const auto config = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0);
        const auto plan   = irt::sample::engine::makePipeline(config, cv::Size(1280, 720), true);
        ASSERT_NE(plan, nullptr);
        EXPECT_EQ(plan->tensors().at("device_image").width(), 1280);
        EXPECT_EQ(plan->tensors().at("device_image").height(), 720);
        EXPECT_EQ(plan->tensors().at("resized_source").width(), 224);
        EXPECT_EQ(plan->tensors().at("resized_source").height(), 224);
        ASSERT_TRUE(plan->tensors().contains("converted"));

        const auto resize_it = std::find_if(plan->nodes().begin(), plan->nodes().end(),
                                            [](const irt::engine::PipelinePlan::Node &node)
                                            { return node.type == "cvcuda.resize"; });
        ASSERT_NE(resize_it, plan->nodes().end());
        const auto &options = std::any_cast<const irt::engine::ResizeOptions &>(resize_it->config.parameters);
        EXPECT_EQ(options.preprocess.source_width, 0);
        EXPECT_EQ(options.preprocess.max_source_width, 1280);
        EXPECT_EQ(options.preprocess.max_source_height, 720);
    }

    // 2. CenterCrop with matching src/dst color omits cvcuda.cvt_color and writes only the requested crop.
    {
        auto config                        = irt::sample::engine::makeConfig("resnet18", std::filesystem::path("resnet18.engine"), 0);
        config.preprocess.padding_mode     = irt::PaddingMode::CenterCrop;
        config.preprocess.src_color        = irt::ColorFormat::RGB;
        config.preprocess.dst_color        = irt::ColorFormat::RGB;
        config.preprocess.max_source_width  = 640;
        config.preprocess.max_source_height = 180;

        // Passing {0, 0} falls back to config.preprocess.max_source_*.
        const auto plan = irt::sample::engine::makePipeline(config, cv::Size(0, 0), true);
        ASSERT_NE(plan, nullptr);
        EXPECT_EQ(plan->tensors().at("device_image").width(), 640);
        EXPECT_EQ(plan->tensors().at("device_image").height(), 180);
        EXPECT_EQ(plan->tensors().at("resized_source").width(), 224);
        EXPECT_EQ(plan->tensors().at("resized_source").height(), 224);
        EXPECT_FALSE(plan->tensors().contains("cropped_source"));
        EXPECT_FALSE(plan->tensors().contains("converted"));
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
