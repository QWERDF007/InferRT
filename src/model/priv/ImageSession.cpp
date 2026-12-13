#include "ImageSession.hpp"

#include <CudaDeviceScope.hpp>
#include <inferrt/model/ModelFactory.hpp>
#include <inferrt/model/Utils.hpp>

#include <climits>
#include <filesystem>

namespace irt::model::priv {
namespace {
void validate(bool ok, const char *message)
{
    if (!ok)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, message);
}

using internal::CudaDeviceScope;

} // namespace

internal::ImageTaskSource ImageSession::source() const
{
    return {plan_, runtime_, writer_->spec()};
}

BufferView ImageSession::Port::bind(IModel &model, size_t batch)
{
    auto &shape = info.desc.shape;
    shape       = model.tensorShape(info.name);
    validate(shape.rank() > 0 && shape[0] == int64_t(batch), "Image model port batch mismatch");
    const auto count = shape.elementCount();
    validate(count > 0, "Empty image model port");
    host.resize(count);
    if (onDevice())
        device.resize(count);
    auto view = BufferView::fromBytes(onDevice() ? device.data() : host.data(), host.sizeBytes(), info.desc.memory_kind,
                                      info.name);
    view.desc = info.desc;
    return view;
}

ImageSession::ImageSession(const std::string &path, const ImageSessionConfig &config, const Prepare &prepare)
{
    const auto runtime = ModelRuntime::parse(config.runtime);
    const bool trt     = runtime.backend() == ModelRuntime::Backend::TensorRT;
    const bool native  = isModelWeightsFile(path);
    const auto ext     = std::filesystem::path(path).extension().string();
    validate(!native || !config.model.empty(), "Native weights require a model name");
    validate(config.max_batch == 1 || (config.max_batch > 1 && native && trt),
             "max_batch must be positive and applies only to native TensorRT builds");
    validate(native || ext == ".engine" || ext == ".onnx", "Expected weights, .engine or .onnx");
    validate(ext != ".engine" || trt, "An engine requires TensorRT");
    validate(config.input_size == cv::Size{} || !config.input_size.empty(), "Invalid model input size");
    validate(config.classes >= 0 && config.classes < INT_MAX, "Invalid class count");
    if (runtime.device() == ModelRuntime::Device::GPU)
        device_ = runtime.deviceId();
    CudaDeviceScope scope(device_);
    auto            cfg = std::make_unique<IModelConfig>();
    cfg->setRuntime(runtime);
    if (config.max_batch > 1)
        cfg->setDynamicBatchRange(1, 1, config.max_batch);
    if (!config.input_size.empty())
        cfg->setInputShape({1, 3, config.input_size.height, config.input_size.width});
    if (config.classes)
        cfg->setNumClasses(config.classes);
    auto model = CreateModel(native ? config.model : "onnx", std::move(cfg));
    validate(bool(model), "Unknown image model");
    if (ext == ".engine" || (!trt && !native))
        model->load(path);
    else
        model->build(path);
    auto        plan   = std::make_shared<internal::ImagePlan>(std::move(model), device_);
    const auto &inputs = plan->input_ports;
    validate(inputs.size() == 1, "Image task expects exactly one input");
    input_.info      = inputs.front();
    const auto &dims = input_.info.desc.shape;
    validate(dims.rank() == 4 && dims[1] == 3 && dims[2] > 0 && dims[2] <= INT_MAX && dims[3] > 0 && dims[3] <= INT_MAX,
             "Expected NCHW image input with static spatial dimensions");
    size_ = cv::Size(int(dims[3]), int(dims[2]));
    validate(config.input_size.empty() || config.input_size == size_, "Input size differs from model");
    const auto &ports     = plan->output_ports;
    auto        supported = [](const TensorInfo &port)
    {
        return port.desc.data_type == TensorDataType::F32
            && (port.desc.memory_kind == MemoryKind::DEVICE || port.desc.memory_kind == MemoryKind::HOST);
    };
    validate(supported(input_.info) && std::all_of(ports.begin(), ports.end(), supported),
             "Expected host or device float32 image model ports");
    writer_ = std::make_unique<vision::CpuImagePreprocessor>(prepare(size_, ports));
    for (const auto &port : ports) outputs_.emplace_back().info = port;
    plan_    = std::move(plan);
    runtime_ = runtime;
}

ImageSession::~ImageSession()
{
    CudaDeviceScope scope(device_, CudaDeviceScope::Cleanup{});
    outputs_.clear();
    input_.device.reset();
    plan_.reset();
}

ImageSession::Batch ImageSession::run(std::span<const cv::Mat> images)
{
    validate(!images.empty() && images.size() <= INT_MAX, "Invalid image batch size");
    for (const auto &image : images)
        validate(!image.empty() && image.dims == 2 && image.type() == CV_8UC3, "Expected uint8 BGR images");
    Batch           batch{std::unique_lock(mutex_), {}};
    CudaDeviceScope scope(device_);
    auto           &model = *plan_->model;
    model.setTensorShape(input_.info.name, {int(images.size()), 3, size_.height, size_.width});
    std::vector<BufferView> bindings;
    bindings.push_back(input_.bind(model, images.size()));
    for (auto &port : outputs_) bindings.push_back(port.bind(model, images.size()));
    const auto stride = input_.host.size() / images.size();
    for (size_t i = 0; i < images.size(); ++i)
        writer_->write(images[i], static_cast<float *>(input_.host.data()) + stride * i, stride);
    if (input_.onDevice())
    {
        const auto stream = reinterpret_cast<cudaStream_t>(model.resolveExecutionStream());
        checkCuda(cudaMemcpyAsync(input_.device.data(), input_.host.data(), input_.host.sizeBytes(),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload images");
        checkCuda(cudaStreamSynchronize(stream), "Complete image upload");
    }
    model.infer(bindings);

    batch.outputs.reserve(outputs_.size());
    for (auto &port : outputs_)
    {
        if (port.onDevice())
            checkCuda(cudaMemcpy(port.host.data(), port.device.data(), port.host.sizeBytes(), cudaMemcpyDeviceToHost),
                      "Read image model output");
        batch.outputs.push_back({
            port.info,
            {static_cast<const float *>(port.host.data()), port.host.size()}
        });
    }
    return batch;
}
} // namespace irt::model::priv
