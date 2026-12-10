
#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>

#include <algorithm>
#include <utility>

namespace irt::engine {
std::shared_ptr<const PipelinePlan> makeImagePipeline(const irt::PreprocessSpec &preprocess, const MemoryKind model_memory)
{
    preprocess.validate();
    if (model_memory != MemoryKind::DEVICE && (model_memory != MemoryKind::HOST || preprocess.backend != irt::PreprocessBackend::CPU))
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "A host image pipeline requires CPU preprocessing");

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    const auto model_input = TensorDesc(TensorDataType::F32, TensorLayout::NCHW, model_memory,
                                    preprocess.input_width, preprocess.input_height, preprocess.input_channels);
    builder.addTensor("model_input", model_input).setModelInput("model_input");

    if (preprocess.backend == irt::PreprocessBackend::CPU)
    {
        if (model_memory == MemoryKind::HOST)
        {
            builder.addNode("cpu.image_to_tensor", {{}, {"model_input"}, CpuImageToTensorOptions{preprocess}});
            return builder.build(std::move(registry));
        }
        builder.addTensor("host_input", TensorDesc(TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST,
                                               preprocess.input_width, preprocess.input_height,
                                               preprocess.input_channels));
        builder.addNode("cpu.image_to_tensor",
                        {
                            {},
                            {"host_input"},
                            CpuImageToTensorOptions{preprocess}
        });
        builder.addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}});
        return builder.build(std::move(registry));
    }

    const bool dynamic_source = (preprocess.source_width == 0 && preprocess.source_height == 0);
    const int  buf_width      = dynamic_source ? preprocess.max_source_width : preprocess.source_width;
    const int  buf_height     = dynamic_source ? preprocess.max_source_height : preprocess.source_height;
    if (buf_width <= 0 || buf_height <= 0)
    {
        throw irt::Exception(
            irt::Status::ERROR_INVALID_ARGUMENT,
            "Legacy CUDA preprocessing requires source_width/source_height or max_source_width/max_source_height");
    }
    const int source_channels      = irt::colorChannels(preprocess.src_color);
    const int destination_channels = irt::colorChannels(preprocess.dst_color);
    auto      source = TensorDesc(TensorDataType::U8, TensorLayout::HWC, MemoryKind::HOST, buf_width, buf_height,
                              source_channels);
    builder.addTensor("host_image", source);
    source.memory_kind = MemoryKind::DEVICE;
    builder.addTensor("device_image", source);
    builder.addNode("cpu.copy_image", {{}, {"host_image"}, {}});
    builder.addNode("cuda.upload", {{"host_image"}, {"device_image"}, {}});

    if (preprocess.padding_mode == irt::PaddingMode::Letterbox)
    {
        std::string letterbox_input = "device_image";
        auto        letterbox_spec  = preprocess;
        if (source_channels != destination_channels)
        {
            builder.addTensor("converted_source",
                              TensorDesc(TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, buf_width, buf_height,
                                     destination_channels));
            builder.addNode("cvcuda.cvt_color", {{"device_image"}, {"converted_source"},
                                                  CvtColorOptions{preprocess}});
            letterbox_input                = "converted_source";
            letterbox_spec.src_color       = preprocess.dst_color;
            letterbox_spec.source_channels = destination_channels;
        }
        builder.addNode("cvcuda.letterbox", {{letterbox_input}, {"model_input"},
                                              LetterBoxOptions{letterbox_spec}});
        return builder.build(std::move(registry));
    }
    else
    {
        int resized_width  = preprocess.input_width;
        int resized_height = preprocess.input_height;
        const bool center_crop = preprocess.padding_mode == irt::PaddingMode::CenterCrop;
        if (center_crop && !dynamic_source)
        {
            const auto geometry = irt::resolvePreprocessGeometry(preprocess, buf_width, buf_height);
            resized_width = geometry.resized_width;
            resized_height = geometry.resized_height;
        }
        const auto resized = TensorDesc(TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, resized_width,
                                    resized_height, source_channels);
        builder.addTensor("resized_source", resized);
        if (center_crop && !dynamic_source)
        {
            builder.addTensor("cropped_source",
                              TensorDesc(TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE,
                                     preprocess.input_width, preprocess.input_height, source_channels));
        }
        builder.addNode("cvcuda.resize", {{"device_image"}, {"resized_source"}, ResizeOptions{preprocess, center_crop && dynamic_source}});
        std::string color_input = "resized_source";
        if (center_crop && !dynamic_source)
        {
            builder.addNode("cuda.center_crop", {{"resized_source"}, {"cropped_source"},
                                                  CenterCropOptions{preprocess}});
            color_input = "cropped_source";
        }
        if (preprocess.src_color == preprocess.dst_color)
        {
            builder.addNode("cvcuda.normalize", {{color_input}, {"model_input"}, NormalizeOptions{preprocess}});
        }
        else
        {
            const auto converted = TensorDesc(TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE,
                                          preprocess.input_width, preprocess.input_height, destination_channels);
            builder.addTensor("converted", converted);
            auto color_spec           = preprocess;
            color_spec.input_channels = destination_channels;
            builder.addNode("cvcuda.cvt_color", {{color_input}, {"converted"}, CvtColorOptions{color_spec}});
            builder.addNode("cvcuda.normalize", {{"converted"}, {"model_input"}, NormalizeOptions{preprocess}});
        }
    }
    return builder.build(std::move(registry));
}

} // namespace irt::engine
