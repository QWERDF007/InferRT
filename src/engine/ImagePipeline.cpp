
#include <inferrt/core/Exception.hpp>
#if INFERRT_ENABLE_CUDA
#    include <inferrt/cvcuda/ImagePreprocess.hpp>
#endif
#include <inferrt/engine/BuiltinOperators.hpp>

#include <algorithm>
#include <utility>

namespace irt::engine {
std::shared_ptr<const PipelinePlan> makeImagePipeline(const irt::PreprocessSpec &preprocess,
                                                      const MemoryKind           model_memory)
{
    preprocess.validate();
    if (model_memory != MemoryKind::DEVICE && model_memory != MemoryKind::HOST)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported model input memory");

    auto registry = std::make_shared<OperatorRegistry>();
    registerBuiltinOperators(*registry);

    PipelineBuilder builder;
    const auto model_input = TensorDesc(TensorDataType::F32, TensorLayout::NCHW, model_memory, preprocess.input_width,
                                        preprocess.input_height, preprocess.input_channels);
    builder.addTensor("model_input", model_input).setModelInput("model_input");

    if (preprocess.backend == irt::PreprocessBackend::CPU)
    {
        if (model_memory == MemoryKind::HOST)
        {
            builder.addNode("cpu.image_to_tensor", {{}, {"model_input"}, CpuImageToTensorOptions{preprocess}});
            return builder.build(std::move(registry));
        }
#if INFERRT_ENABLE_CUDA
        builder.addTensor("host_input",
                          TensorDesc(TensorDataType::F32, TensorLayout::NCHW, MemoryKind::HOST, preprocess.input_width,
                                     preprocess.input_height, preprocess.input_channels));
        builder.addNode("cpu.image_to_tensor", {{}, {"host_input"}, CpuImageToTensorOptions{preprocess}});
        builder.addNode("cuda.upload", {{"host_input"}, {"model_input"}, {}});
        return builder.build(std::move(registry));
#else
        throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                             "Device model input is unavailable in a CPU-only build");
#endif
    }

#if INFERRT_ENABLE_CUDA
    const bool dynamic_source = (preprocess.source_width == 0 && preprocess.source_height == 0);
    const int  buf_width      = dynamic_source ? preprocess.max_source_width : preprocess.source_width;
    const int  buf_height     = dynamic_source ? preprocess.max_source_height : preprocess.source_height;
    if (buf_width <= 0 || buf_height <= 0)
    {
        throw irt::Exception(
            irt::Status::ERROR_INVALID_ARGUMENT,
            "CUDA preprocessing requires source_width/source_height or max_source_width/max_source_height");
    }
    const int source_channels = irt::colorChannels(preprocess.src_color);
    auto      source
        = TensorDesc(TensorDataType::U8, TensorLayout::HWC, MemoryKind::HOST, buf_width, buf_height, source_channels);
    builder.addTensor("host_image", source);
    source.memory_kind = MemoryKind::DEVICE;
    builder.addTensor("device_image", source);
    builder.addNode("cpu.copy_image", {{}, {"host_image"}, {}});
    builder.addNode("cuda.upload", {{"host_image"}, {"device_image"}, {}});

    const auto        bytes    = cvcuda::imagePreprocessWorkspaceBytes(preprocess, buf_width, buf_height);
    const bool        download = model_memory == MemoryKind::HOST;
    const std::string target   = download ? "device_input" : "model_input";
    if (download)
    {
        auto dev        = model_input;
        dev.memory_kind = MemoryKind::DEVICE;
        builder.addTensor(target, dev);
    }
    builder.addNode("cvcuda.image_preprocess", {{"device_image"}, {target}, preprocess, bytes});
    if (download)
        builder.addNode("cuda.download_input", {{target}, {"model_input"}, {}});
    return builder.build(std::move(registry));
#else
    throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                         "CUDA preprocessing is unavailable in a CPU-only build");
#endif
}

} // namespace irt::engine
