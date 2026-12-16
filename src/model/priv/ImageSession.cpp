#include "ImageSession.hpp"

#include <CudaDeviceScope.hpp>
#include <inferrt/util/FileManifest.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/ModelFactory.hpp>
#    include <inferrt/model/Utils.hpp>
#endif

#include <algorithm>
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

BufferView ImageSession::Port::bind(internal::ImagePlan::Program &model, size_t batch)
{
    auto &shape = info.desc.shape;
    shape       = model.tensorShape(info.name);
    validate(shape.rank() > 0 && shape[0] == int64_t(batch), "Image model port batch mismatch");
    const auto count = shape.elementCount();
    validate(count > 0, "Empty image model port");
    host.resize(count);
    void  *address = host.data();
    size_t bytes   = std::span(host).size_bytes();
#if INFERRT_BUILD_TENSORRT
    if (onDevice())
    {
        device.resize(count);
        if (info.desc.data_type == TensorDataType::F16)
        {
            device_f16.resize(count);
            address = device_f16.data();
            bytes   = device_f16.sizeBytes();
        }
        else
        {
            address = device.data();
        }
    }
#else
    validate(!onDevice(), "CPU image session requires host ports");
#endif
    auto view = BufferView::fromBytes(address, bytes, info.desc.memory_kind, info.name);
    view.desc = info.desc;
    return view;
}

ImageSession::ImageSession(const std::string &path, const ImageSessionConfig &config, const Prepare &prepare)
{
    const auto runtime = ModelRuntime::parse(config.runtime);
    validate(config.input_size == cv::Size{} || !config.input_size.empty(), "Invalid model input size");
    validate(config.classes >= 0 && config.classes < INT_MAX, "Invalid class count");
    validate(config.max_batch >= 1, "max_batch must be positive");
#if INFERRT_BUILD_TENSORRT
    const bool trt    = runtime.backend() == ModelRuntime::Backend::TensorRT;
    const bool native = isModelWeightsFile(path);
    const auto ext    = std::filesystem::path(path).extension().string();
    validate(!native || !config.model.empty(), "Native weights require a model name");
    validate(ext != ".engine" || config.max_batch == 1, "Bare TensorRT engines determine their batch range");
    validate(config.max_batch == 1 || trt, "Dynamic max_batch configuration applies only to TensorRT builds");
    validate(native || ext == ".engine" || ext == ".onnx", "Expected weights, .engine or .onnx");
    validate(ext != ".engine" || trt, "An engine requires TensorRT");
    if (runtime.device() == ModelRuntime::Device::GPU)
        device_ = runtime.deviceId();
    CudaDeviceScope scope(device_);
    auto            cfg = std::make_unique<IModelConfig>();
    cfg->setRuntime(runtime);
    if (ext == ".engine")
        validate(!config.precision && !config.strict_precision, "A bare engine cannot prove requested precision");
    if (config.precision)
        cfg->setPrecision(*config.precision);
    cfg->setStrictPrecision(config.strict_precision);
    if (config.max_batch > 1)
        cfg->setDynamicBatchRange(1, 1, config.max_batch);
    if (native && !config.input_size.empty())
        cfg->setInputShape({1, 3, config.input_size.height, config.input_size.width});
    if (config.classes)
        cfg->setNumClasses(config.classes);
    auto model = CreateModel(native ? config.model : "onnx", std::move(cfg));
    validate(bool(model), "Unknown image model");
    const auto digest = util::fileChecksum(path);
    if (ext == ".engine" || (!trt && !native))
        model->load(path);
    else
        model->buildOrLoad(path);
#else
    validate(!config.precision && !config.strict_precision, "External CPU graphs determine precision");
    validate(runtime.isCpu(), "CPU graphs require a CPU runtime and use the graph batch range");
    const auto digest = util::fileChecksum(path);
    auto       model  = loadGraph(path, runtime);
#endif
    auto        plan   = std::make_shared<internal::ImagePlan>(std::move(model), device_);
    const auto &inputs = plan->input_ports;
    validate(inputs.size() == 1, "Image task expects exactly one input");
    input_.info      = inputs.front();
    const auto &dims = input_.info.desc.shape;
    validate(dims.rank() == 4 && (dims[1] == 1 || dims[1] == 3) && dims[2] > 0 && dims[2] <= INT_MAX && dims[3] > 0
                 && dims[3] <= INT_MAX,
             "Expected NCHW image input with 1 or 3 channels and static spatial dimensions");
    channels_ = int(dims[1]);
    size_     = cv::Size(int(dims[3]), int(dims[2]));
    validate(config.input_size.empty() || config.input_size == size_, "Input size differs from model");
    const auto &ports     = plan->output_ports;
    auto        supported = [](const TensorInfo &port)
    {
        if (port.desc.memory_kind != MemoryKind::DEVICE && port.desc.memory_kind != MemoryKind::HOST)
            return false;
        if (port.desc.data_type == TensorDataType::F32)
            return true;
#if INFERRT_BUILD_TENSORRT
        if (port.desc.data_type == TensorDataType::F16 && port.desc.memory_kind == MemoryKind::DEVICE)
            return true;
#endif
        return false;
    };
    validate(supported(input_.info) && std::all_of(ports.begin(), ports.end(), supported),
             "Expected host or device float32/device float16 image model ports");
    auto spec = prepare(size_, ports);
    if (channels_ == 1 && spec.input_channels != 1)
    {
        spec.input_channels  = 1;
        spec.source_channels = 1;
        spec.src_color       = ColorFormat::GRAY;
        spec.dst_color       = ColorFormat::GRAY;
        if (spec.mean.size() != 1)
            spec.mean = {0.0f};
        if (spec.stddev.size() != 1)
            spec.stddev = {1.0f};
    }
    writer_ = std::make_unique<vision::CpuImagePreprocessor>(std::move(spec));
    for (const auto &port : ports)
        outputs_.emplace_back().info = port;
#if INFERRT_BUILD_TENSORRT
    const bool is_native_weights = isModelWeightsFile(path);
#else
    const bool is_native_weights = false;
#endif
    const auto file_name = std::filesystem::path(path).filename().string();
    if (digest != util::fileChecksum(path))
        throw Exception(Status::INVALID_OPERATION, "Model file changed during image session construction");
    summary_.model_name  = !config.model.empty() ? config.model : (file_name.empty() ? std::string("external") : file_name);
    summary_.runtime     = runtime.toString();
    summary_.device      = modelRuntimeDeviceString(runtime);
    summary_.requested_precision = config.precision ? modelPrecisionName(*config.precision) : std::string("default");
    summary_.verified_precision =
        resolveVerifiedComputePrecision(runtime.backend(), is_native_weights, config.precision);
    summary_.preprocess_backend = "cpu";
    summary_.input_memory       = input_.onDevice() ? "device" : "host";
    summary_.input_width        = size_.width;
    summary_.input_height       = size_.height;
    summary_.max_batch =
        plan->caps.fixed_batch_size > 0 ? plan->caps.fixed_batch_size : std::max(1, config.max_batch);
    summary_.cache_identity  = (file_name.empty() ? std::string("source") : file_name) + "#" + digest.substr(0, 12);
    summary_.workspace_bytes = plan->caps.session_device_memory_bytes;
    plan_    = std::move(plan);
    runtime_ = runtime;
}

ImageSession::~ImageSession()
{
    CudaDeviceScope scope(device_, CudaDeviceScope::Cleanup{});
    outputs_.clear();
#if INFERRT_BUILD_TENSORRT
    input_.device_f16.reset();
    input_.device.reset();
#endif
    plan_.reset();
}

ImageSession::Batch ImageSession::run(std::span<const cv::Mat> images)
{
    validate(!images.empty() && images.size() <= INT_MAX, "Invalid image batch size");
    const int expected_type = channels_ == 1 ? CV_8UC1 : CV_8UC3;
    for (const auto &image : images)
        validate(!image.empty() && image.dims == 2 && image.type() == expected_type,
                 channels_ == 1 ? "Expected uint8 grayscale images" : "Expected uint8 BGR images");
    Batch           batch{std::unique_lock(mutex_), {}};
    CudaDeviceScope scope(device_);
    auto           &model = *plan_->model;
    model.setTensorShape(input_.info.name, {int(images.size()), channels_, size_.height, size_.width});
    std::vector<BufferView> bindings;
    bindings.push_back(input_.bind(model, images.size()));
    for (auto &port : outputs_)
        bindings.push_back(port.bind(model, images.size()));
    const auto stride = input_.host.size() / images.size();
    for (size_t i = 0; i < images.size(); ++i)
        writer_->write(images[i], static_cast<float *>(input_.host.data()) + stride * i, stride);
#if INFERRT_BUILD_TENSORRT
    const auto stream = reinterpret_cast<cudaStream_t>(model.resolveExecutionStream());
    if (input_.onDevice())
    {
        checkCuda(cudaMemcpyAsync(input_.device.data(), input_.host.data(), std::span(input_.host).size_bytes(),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload images");
        if (input_.info.desc.data_type == TensorDataType::F16)
        {
            checkCuda(convertHalf(input_.device_f16.data(), static_cast<float *>(input_.device.data()),
                                  input_.host.size(), true, stream),
                      "Convert image input to float16");
        }
        checkCuda(cudaStreamSynchronize(stream), "Complete image upload");
    }
    model.infer(bindings);
#else
    model.execute(bindings);
#endif

    batch.outputs.reserve(outputs_.size());
#if INFERRT_BUILD_TENSORRT
    bool need_d2h_sync = false;
#endif
    for (auto &port : outputs_)
    {
#if INFERRT_BUILD_TENSORRT
        if (port.onDevice())
        {
            if (port.info.desc.data_type == TensorDataType::F16)
            {
                checkCuda(convertHalf(port.device_f16.data(), static_cast<float *>(port.device.data()),
                                      port.host.size(), false, stream),
                          "Convert image output to float32");
            }
            checkCuda(cudaMemcpyAsync(port.host.data(), port.device.data(), std::span(port.host).size_bytes(),
                                      cudaMemcpyDeviceToHost, stream),
                      "Read image model output");
            need_d2h_sync = true;
        }
#endif
        batch.outputs.push_back({
            port.info,
            {static_cast<const float *>(port.host.data()), port.host.size()}
        });
    }
#if INFERRT_BUILD_TENSORRT
    if (need_d2h_sync)
        checkCuda(cudaStreamSynchronize(stream), "Complete image model outputs");
#endif
    return batch;
}
} // namespace irt::model::priv
