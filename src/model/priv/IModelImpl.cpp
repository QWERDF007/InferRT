#include "IModelImpl.hpp"

#include "BackendRuntime.hpp"
#include "BackendUtils.hpp"
#include "GraphBuilder.hpp"
#include "WeightLoader.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/model/ModelFactory.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <unordered_set>

namespace irt::model::priv {

namespace {

/**
 * @brief 校验模型的类别数量和输入尺寸配置是否合法。
 * @param config 待校验的模型配置。
 */
void ValidatePositiveModelDimensions(const IModelConfig &config)
{
    if (config.numClasses() <= 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "num_classes must be positive, got %d",
                             config.numClasses());
    }

    const auto &input_shapes = config.inputShapes();
    if (input_shapes.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "at least one input shape is required");
    }

    for (size_t i = 0; i < input_shapes.size(); ++i)
    {
        const auto &input_shape = input_shapes[i];
        if (input_shape.rank() != 4 || input_shape[0] <= 0 || input_shape[1] <= 0 || input_shape[2] <= 0
            || input_shape[3] <= 0)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "input shape at index %zu must be positive, got N=%lld C=%lld H=%lld W=%lld", i,
                                 static_cast<long long>(input_shape.rank() > 0 ? input_shape[0] : 0),
                                 static_cast<long long>(input_shape.rank() > 1 ? input_shape[1] : 0),
                                 static_cast<long long>(input_shape.rank() > 2 ? input_shape[2] : 0),
                                 static_cast<long long>(input_shape.rank() > 3 ? input_shape[3] : 0));
        }
    }
}

/**
 * @brief 校验输入张量名称列表是否合法，并确认其数量与输入尺寸一一对应。
 * @param config 待校验的模型配置。
 */
void ValidateInputTensorConfig(const IModelConfig &config)
{
    const auto &input_shapes       = config.inputShapes();
    const auto &input_tensor_names = config.inputTensorNames();

    if (input_tensor_names.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "at least one input tensor name is required");
    }

    if (input_tensor_names.size() != input_shapes.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "input tensor name count (%zu) must match input shape count (%zu)",
                             input_tensor_names.size(), input_shapes.size());
    }

    for (const auto &input_tensor_name : input_tensor_names)
    {
        if (input_tensor_name.empty())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "input tensor name must not be empty");
        }
    }
}

/**
 * @brief 校验主输出张量名称列表是否合法。
 * @param config 待校验的模型配置。
 */
void ValidatePrimaryOutputTensorConfig(const IModelConfig &config)
{
    const auto &output_tensor_names = config.outputTensorNames();

    if (output_tensor_names.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "at least one output tensor name is required");
    }

    for (const auto &output_tensor_name : output_tensor_names)
    {
        if (output_tensor_name.empty())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "output tensor name must not be empty");
        }
    }
}

/**
 * @brief 校验特征提取相关配置是否合法。
 *
 * 包括特征张量名称、导出名称数量匹配关系，以及 featureOnly 模式下的必填项约束。
 *
 * @param config 待校验的模型配置。
 */
void ValidateFeatureTensorConfig(const IModelConfig &config)
{
    const auto &feature_tensor_names = config.featureTensorNames();
    const auto &output_tensor_names  = config.outputTensorNames();

    for (const auto &feature_tensor_name : feature_tensor_names)
    {
        if (feature_tensor_name.empty())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "feature tensor name must not be empty");
        }
    }

    if (!config.featureOnly())
    {
        return;
    }

    if (feature_tensor_names.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "featureTensorNames must not be empty when featureOnly is enabled");
    }

    if (output_tensor_names.size() != feature_tensor_names.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "output tensor name count (%zu) must match feature tensor count (%zu) when featureOnly "
                             "is enabled",
                             output_tensor_names.size(), feature_tensor_names.size());
    }
}

/**
 * @brief 校验动态 batch profile 配置是否可用于当前模型。
 * @param impl 模型内部实现对象。
 */
void ValidateDynamicBatchConfig(const IModelImpl &impl, const IModelConfig &config)
{
    if (config.runtime().backend() != ModelRuntime::Backend::TensorRT || !config.dynamicBatch())
    {
        return;
    }

    if (!impl.supportsDynamicBatch())
    {
        throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED, "%s TensorRT network does not support dynamic batch yet",
                             impl.name().c_str());
    }

    if (config.minBatchSize() <= 0 || config.optBatchSize() <= 0 || config.maxBatchSize() <= 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "dynamic batch range must be positive, got min=%d opt=%d max=%d", config.minBatchSize(),
                             config.optBatchSize(), config.maxBatchSize());
    }

    if (config.minBatchSize() > config.optBatchSize() || config.optBatchSize() > config.maxBatchSize())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "dynamic batch range must satisfy min <= opt <= max, got min=%d opt=%d max=%d",
                             config.minBatchSize(), config.optBatchSize(), config.maxBatchSize());
    }

    for (size_t i = 0; i < config.inputShapes().size(); ++i)
    {
        const auto &shape = config.inputShapes()[i];
        if (shape.empty() || shape[0] < config.minBatchSize() || shape[0] > config.maxBatchSize())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "input shape batch at index %zu must be within dynamic batch range [%d, %d], got %lld",
                                 i, config.minBatchSize(), config.maxBatchSize(),
                                 static_cast<long long>(shape.empty() ? 0 : shape[0]));
        }
    }
}

/**
 * @brief 校验主输出张量名称不存在重复项。
 * @param config 待校验的模型配置。
 */
void ValidateUniqueOutputTensorNames(const IModelConfig &config)
{
    std::unordered_set<std::string> unique_output_names;
    for (const auto &output_tensor_name : config.outputTensorNames())
    {
        if (!unique_output_names.insert(output_tensor_name).second)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "duplicate output tensor name: %s",
                                 output_tensor_name.c_str());
        }
    }
}

/**
 * @brief 在构建或加载模型前验证配置合法性。
 * @param impl 模型内部实现对象。
 */
void ValidateModelConfig(const IModelImpl &impl, const IModelConfig &config)
{
    ValidatePositiveModelDimensions(config);
    ValidateInputTensorConfig(config);
    ValidatePrimaryOutputTensorConfig(config);
    ValidateFeatureTensorConfig(config);
    ValidateUniqueOutputTensorNames(config);
    ValidateDynamicBatchConfig(impl, config);

    config.runtime().validate();
}

/**
 * @brief 根据权重文件路径生成 engine 文件路径。
 * @param impl 模型内部实现对象。
 * @param weights_file 权重文件路径。
 * @return 对应的 engine 文件路径。
 */
std::string BuildEngineFileName(const IModelImpl &impl, const std::string &weights_file)
{
    return irt::util::deriveOutputFilePathFromSource(weights_file, impl.engineExtension()).string();
}

std::string boolValue(bool value)
{
    return value ? "true" : "false";
}

std::string joinStrings(const std::vector<std::string> &values)
{
    std::ostringstream stream;
    for (size_t i = 0; i < values.size(); ++i)
    {
        if (i > 0)
        {
            stream << ',';
        }
        stream << values[i];
    }
    return stream.str();
}

std::string inputShapesValue(const std::vector<irt::Shape> &input_shapes)
{
    std::ostringstream stream;
    for (size_t i = 0; i < input_shapes.size(); ++i)
    {
        if (i > 0)
        {
            stream << ';';
        }
        const auto &shape = input_shapes[i];
        for (size_t dim = 0; dim < shape.rank(); ++dim)
        {
            if (dim > 0)
            {
                stream << ',';
            }
            stream << shape[dim];
        }
    }
    return stream.str();
}

std::string absolutePathValue(const std::string &path)
{
    return path.empty() ? std::string{} : std::filesystem::absolute(path).generic_string();
}

irt::util::ManifestEntries engineManifestEntries(const IModelImpl &impl, const std::string &source_file,
                                                 const std::string &engine_file)
{
    const auto &config = impl.modelConfig();
    return {
        {             "version",                impl.engineCacheVersion()},
        {                "kind",                        "tensorrt_engine"},
        {          "model_name",                              impl.name()},
        {         "source_file",           absolutePathValue(source_file)},
        {         "engine_file",           absolutePathValue(engine_file)},
        {         "num_classes",      std::to_string(config.numClasses())},
        {            "precision",             modelPrecisionName(config.precision())},
        {             "runtime",                  config.runtime().toString()},
        {        "input_shapes",   inputShapesValue(config.inputShapes())},
        {  "input_tensor_names",   joinStrings(config.inputTensorNames())},
        { "output_tensor_names",  joinStrings(config.outputTensorNames())},
        {       "dynamic_batch",         boolValue(config.dynamicBatch())},
        {      "min_batch_size",    std::to_string(config.minBatchSize())},
        {      "opt_batch_size",    std::to_string(config.optBatchSize())},
        {      "max_batch_size",    std::to_string(config.maxBatchSize())},
        {        "feature_only",          boolValue(config.featureOnly())},
        {"feature_tensor_names", joinStrings(config.featureTensorNames())},
    };
}

void writeEngineManifest(const IModelImpl &impl, const std::string &source_file, const std::string &engine_file)
{
    irt::util::writeJsonManifest(irt::util::manifestPathForDataFile(engine_file),
                                 engineManifestEntries(impl, source_file, engine_file));
}

bool engineManifestMatches(const IModelImpl &impl, const std::string &source_file, const std::string &engine_file)
{
    const auto manifest = irt::util::loadJsonManifest(irt::util::manifestPathForDataFile(engine_file));
    if (manifest.empty())
    {
        return false;
    }

    auto entries = engineManifestEntries(impl, source_file, engine_file);

    // ponytail: dynamic batch engine supports any opt in [stored_min, stored_max]
    if (irt::util::manifestValueEquals(manifest, "dynamic_batch", "true") && impl.modelConfig().dynamicBatch())
    {
        const auto stored_min = std::stoi(irt::util::manifestValue(manifest, "min_batch_size"));
        const auto stored_max = std::stoi(irt::util::manifestValue(manifest, "max_batch_size"));
        const auto cur_opt    = impl.modelConfig().optBatchSize();
        if (cur_opt >= stored_min && cur_opt <= stored_max)
        {
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                                         [](const auto &e) { return e.first == "opt_batch_size"; }),
                          entries.end());
        }
    }

    return irt::util::manifestMatches(manifest, entries);
}

std::string weightsChecksum(const std::string &source)
{
    std::ifstream in(std::filesystem::u8path(source), std::ios::binary);
    if (!in)
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot open weights: %s", source.c_str());
    std::array<char, 65536> buffer;
    uint64_t                hash = 14695981039346656037ULL;
    while (in.read(buffer.data(), buffer.size()) || in.gcount())
        for (std::streamsize i = 0; i < in.gcount(); ++i)
        {
            hash ^= static_cast<unsigned char>(buffer[size_t(i)]);
            hash *= 1099511628211ULL;
        }
    if (!in.eof())
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot read weights: %s", source.c_str());
    return std::to_string(hash);
}

irt::util::ManifestEntries portableManifest(const IModelImpl &impl, const std::string &source,
                                            const irt::util::ManifestMap &stored = {})
{
    const auto  path   = std::filesystem::u8path(source);
    const auto stamp = irt::util::readFileStamp(path);
    const auto size = std::to_string(stamp.size);
    const auto mtime = std::to_string(stamp.modified.time_since_epoch().count());
    const auto  cached = irt::util::manifestValue(stored, "weights_fnv1a64");
    const auto  hash   = !cached.empty() && irt::util::manifestValueEquals(stored, "weights_size", size)
                           && irt::util::manifestValueEquals(stored, "weights_mtime", mtime)
                           ? cached
                           : weightsChecksum(source);
    const auto &c      = impl.modelConfig();
    return {
        {           "kind",                           "inferrt_onnx"},
        {         "schema", "1/opset17/" + impl.engineCacheVersion()},
        {"weights_fnv1a64",                                     hash},
        {   "weights_size",                                     size},
        {  "weights_mtime",                                    mtime},
        {          "model",                              impl.name()},
        {    "num_classes",           std::to_string(c.numClasses())},
        {   "input_shapes",        inputShapesValue(c.inputShapes())},
        {         "inputs",        joinStrings(c.inputTensorNames())},
        {        "outputs",       joinStrings(c.outputTensorNames())},
        {       "features",      joinStrings(c.featureTensorNames())},
        {   "feature_only",               boolValue(c.featureOnly())},
        {  "dynamic_batch",              boolValue(c.dynamicBatch())}
    };
}

std::filesystem::path portableSidecar(std::filesystem::path path)
{
    path += ".manifest.json";
    return path;
}

} // namespace

IModelImpl::~IModelImpl() = default;

std::unique_ptr<irt::model::IBackendRuntime> IModelImpl::createBackendRuntime(
    const ModelRuntime::Backend backend) const
{
    if (backend_factory_ == nullptr)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Backend runtime factory is not initialized");
    }
    auto runtime = backend_factory_(backend);
    if (!runtime)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Backend runtime factory returned nullptr");
    }
    return runtime;
}

LogLevel IModelImpl::logLevel() const noexcept
{
    return backend_runtime_ ? backend_runtime_->logLevel() : LogLevel::Warning;
}

void IModelImpl::setModelConfig(std::unique_ptr<IModelConfig> config)
{
    const auto severity = logLevel();
    auto new_config     = config ? std::move(config) : std::make_unique<IModelConfig>();
    normalizeModelConfig(*new_config);
    ValidateModelConfig(*this, *new_config);
    auto new_backend_runtime = createBackendRuntime(new_config->runtime().backend());
    if (!new_backend_runtime)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to create backend runtime for %s",
                             ModelRuntime::backendName(new_config->runtime().backend()));
    }
    new_backend_runtime->setLogLevel(severity);

    // 原子提交新状态
    config_          = std::move(new_config);
    backend_runtime_ = std::move(new_backend_runtime);
    onnx_program_.reset();
    onnx_manifest_.clear();
}

void IModelImpl::replaceModelConfigWithoutReset(std::unique_ptr<IModelConfig> config)
{
    config_ = config ? std::move(config) : std::make_unique<IModelConfig>();
    normalizeModelConfig(*config_);
}

const IModelConfig &IModelImpl::modelConfig() const noexcept
{
    return *config_;
}

TRTParams &IModelImpl::trtParams()
{
    return tensorRTBackend().params();
}

const TRTParams &IModelImpl::trtParams() const
{
    return tensorRTBackend().params();
}

std::vector<std::string> IModelImpl::ioTensorNames(const irt::TensorIOMode mode) const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->ioTensorNames(mode);
}

std::vector<irt::TensorInfo> IModelImpl::inputs() const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->inputs();
}

std::vector<irt::TensorInfo> IModelImpl::outputs() const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->outputs();
}

irt::ExecutionCapabilities IModelImpl::capabilities() const
{
    if (!backend_runtime_ || !config_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }

    auto capabilities = backend_runtime_->capabilities();
    capabilities.supports_feature_outputs = config_->featureOnly() || !config_->featureTensorNames().empty();
    return capabilities;
}

std::unique_ptr<irt::ITensorRuntimeSession> IModelImpl::createSession() const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->createSession();
}

void IModelImpl::executeSession(irt::ITensorRuntimeSession &session,
                                const std::span<const irt::BufferView> buffers,
                                const irt::ExecuteOptions options) const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    backend_runtime_->executeSession(session, buffers, options);
}

irt::Shape IModelImpl::tensorShape(const std::string &tensor_name) const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->tensorShape(tensor_name);
}

irt::TensorDataType IModelImpl::tensorDataType(const std::string &tensor_name) const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->tensorDataType(tensor_name);
}

irt::MemoryKind IModelImpl::ioMemoryKind(const irt::TensorIOMode mode) const
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->ioMemoryKind(mode);
}

void IModelImpl::setTensorShape(const std::string &tensor_name, const irt::Shape &shape)
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    backend_runtime_->setInputShape(tensor_name, shape);
}

void IModelImpl::setInputShape(const std::string &tensor_name, irt::Shape shape)
{
    setTensorShape(tensor_name, shape);
}

void IModelImpl::setStream(const std::uintptr_t stream)
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    backend_runtime_->setStream(stream);
}

void IModelImpl::clearStream()
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    backend_runtime_->clearStream();
}

void IModelImpl::setLogLevel(const LogLevel level)
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    backend_runtime_->setLogLevel(level);
}

nvinfer1::ITensor *IModelImpl::addInputTensor(nvinfer1::INetworkDefinition *network, const nvinfer1::Dims &dims,
                                              nvinfer1::DataType data_type, size_t input_index) const
{
    const auto &tensor_names = modelConfig().inputTensorNames();
    if (input_index >= tensor_names.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "input index %zu is out of range for %zu configured input tensor names", input_index,
                             tensor_names.size());
    }

    auto network_dims = dims;
    if (modelConfig().dynamicBatch() && network_dims.nbDims > 0)
    {
        network_dims.d[0] = -1;
    }

    return network->addInput(tensor_names[input_index].c_str(), data_type, network_dims);
}

nvinfer1::ITensor *IModelImpl::addInputTensor(nvinfer1::INetworkDefinition *network, nvinfer1::DataType data_type,
                                              size_t input_index) const
{
    const auto &shapes = modelConfig().inputShapes();
    if (input_index >= shapes.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "input index %zu is out of range for %zu configured input shapes", input_index,
                             shapes.size());
    }

    return addInputTensor(network, ShapeToDims(shapes[input_index]), data_type, input_index);
}

void IModelImpl::markOutputTensors(nvinfer1::INetworkDefinition           *network,
                                   const std::vector<nvinfer1::ITensor *> &outputs) const
{
    const auto &tensor_names = modelConfig().outputTensorNames();
    if (outputs.size() != tensor_names.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "output tensor count mismatch: got %zu tensors but %zu names were configured",
                             outputs.size(), tensor_names.size());
    }

    for (size_t i = 0; i < outputs.size(); ++i)
    {
        if (outputs[i] == nullptr)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "output tensor at index %zu is null", i);
        }

        outputs[i]->setName(tensor_names[i].c_str());
        network->markOutput(*outputs[i]);
    }
}

void IModelImpl::markFeatureOutputTensors(nvinfer1::INetworkDefinition *network,
                                          const NamedTensorMap         &named_tensors) const
{
    const auto  feature_outputs = resolveFeatureTensors(named_tensors);
    const auto &tensor_names    = modelConfig().outputTensorNames();
    if (feature_outputs.size() != tensor_names.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "feature output tensor count mismatch: got %zu tensors but %zu names were configured",
                             feature_outputs.size(), tensor_names.size());
    }

    for (size_t i = 0; i < feature_outputs.size(); ++i)
    {
        if (feature_outputs[i] == nullptr)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "feature output tensor at index %zu is null", i);
        }

        feature_outputs[i]->setName(tensor_names[i].c_str());
        network->markOutput(*feature_outputs[i]);
    }
}

bool IModelImpl::tryMarkFeatureOutputTensors(nvinfer1::INetworkDefinition *network,
                                             const NamedTensorMap         &named_tensors) const
{
    const auto &feature_tensor_names = modelConfig().featureTensorNames();
    if (feature_tensor_names.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "feature tensor names must not be empty");
    }

    for (const auto &feature_tensor_name : feature_tensor_names)
    {
        if (named_tensors.find(feature_tensor_name) == named_tensors.end())
        {
            return false;
        }
    }

    markFeatureOutputTensors(network, named_tensors);
    return true;
}

void IModelImpl::initLogger()
{
    tensorRTBackend().initLogger(name());
}

std::vector<nvinfer1::ITensor *> IModelImpl::resolveFeatureTensors(const NamedTensorMap &named_tensors) const
{
    std::vector<nvinfer1::ITensor *> outputs;
    const auto                      &feature_tensor_names = modelConfig().featureTensorNames();
    outputs.reserve(feature_tensor_names.size());

    for (const auto &feature_tensor_name : feature_tensor_names)
    {
        const auto it = named_tensors.find(feature_tensor_name);
        if (it == named_tensors.end())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Requested feature tensor is not available: %s",
                                 feature_tensor_name.c_str());
        }
        if (it->second == nullptr)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Requested feature tensor is null: %s",
                                 feature_tensor_name.c_str());
        }
        outputs.push_back(it->second);
    }

    return outputs;
}

void IModelImpl::infer(std::span<const irt::BufferView> buffers, const std::uintptr_t stream, const bool non_blocking)
{
    execute(buffers, irt::ExecuteOptions{stream, non_blocking});
}

void IModelImpl::forwardFeatures(std::span<const irt::BufferView> buffers, const std::uintptr_t stream,
                                 const bool non_blocking)
{
    execute(buffers, irt::ExecuteOptions{stream, non_blocking});
}
void IModelImpl::buildRuntimeFromWeights(const std::string                                         &weights_file,
                                         const std::function<void(nvinfer1::INetworkDefinition *)> &build_fn)
{
    ValidateModelConfig(*this, modelConfig());
    auto new_backend = createBackendRuntime(modelConfig().runtime().backend());
    if (!new_backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Failed to create backend runtime");
    }
    new_backend->setLogLevel(logLevel());
    auto *trt_backend = dynamic_cast<TensorRTBackend *>(new_backend.get());
    if (!trt_backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "TensorRT backend runtime is not initialized");
    }
    trt_backend->buildFromNetwork(weights_file, name(), modelConfig(), build_fn, tensorRTBackend());
    backend_runtime_ = std::move(new_backend);
}

void IModelImpl::loadRuntimeFromFile(const std::string &engine_file)
{
    ValidateModelConfig(*this, modelConfig());
    auto new_backend = createBackendRuntime(modelConfig().runtime().backend());
    if (!new_backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Failed to create backend runtime");
    }
    new_backend->setLogLevel(logLevel());
    auto *trt_backend = dynamic_cast<TensorRTBackend *>(new_backend.get());
    if (!trt_backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "TensorRT backend runtime is not initialized");
    }
    trt_backend->load(engine_file, modelConfig(), name());
    backend_runtime_ = std::move(new_backend);
}

void IModelImpl::saveRuntimeToFile(const std::string &engine_file) const
{
    tensorRTBackend().save(engine_file);
}

bool IModelImpl::usesTensorRTBackend() const noexcept
{
    return modelConfig().runtime().backend() == ModelRuntime::Backend::TensorRT;
}

TensorRTBackend &IModelImpl::tensorRTBackend()
{
    auto *backend = backend_runtime_ ? dynamic_cast<TensorRTBackend *>(backend_runtime_.get()) : nullptr;
    if (!backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "TensorRT backend runtime is not initialized");
    }
    return *backend;
}

const TensorRTBackend &IModelImpl::tensorRTBackend() const
{
    auto *backend = backend_runtime_ ? dynamic_cast<const TensorRTBackend *>(backend_runtime_.get()) : nullptr;
    if (!backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "TensorRT backend runtime is not initialized");
    }
    return *backend;
}

void IModelImpl::syncModelConfigFromBackendRuntime(IModelConfig &config,
                                                   const irt::model::IBackendRuntime &backend)
{
    // Keep the public configuration concrete.  Graph backends expose symbolic
    // dimensions as negative values (usually only batch), while the config is
    // also used to allocate buffers and therefore cannot store those values.
    const auto configured_shapes = config.inputShapes();
    const auto input_names  = backend.ioTensorNames(irt::TensorIOMode::Input);
    const auto output_names = backend.ioTensorNames(irt::TensorIOMode::Output);
    config.setInputTensorNames(input_names);
    config.setOutputTensorNames(output_names);

    if (input_names.empty() || output_names.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Backend runtime must expose at least one input and one output tensor");
    }

    // Read the backend dtype metadata while the temporary runtime is still
    // isolated.  A malformed or unsupported descriptor must not be published
    // alongside an otherwise valid-looking configuration.
    for (const auto &name : input_names)
    {
        if (irt::dataTypeSize(backend.tensorDataType(name)) == 0)
        {
            throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED,
                                 "Backend input tensor has unsupported data type: %s", name.c_str());
        }
    }
    for (const auto &name : output_names)
    {
        if (irt::dataTypeSize(backend.tensorDataType(name)) == 0)
        {
            throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED,
                                 "Backend output tensor has unsupported data type: %s", name.c_str());
        }
    }

    std::vector<irt::Shape> input_shapes;
    input_shapes.reserve(input_names.size());
    bool all_inputs_are_4d = !input_names.empty();
    for (size_t input_index = 0; input_index < input_names.size(); ++input_index)
    {
        const auto &input_name = input_names[input_index];
        auto        shape      = backend.tensorShape(input_name);
        if (shape.rank() != 4)
        {
            all_inputs_are_4d = false;
            break;
        }

        const bool has_configured_shape = input_index < configured_shapes.size()
                                          && configured_shapes[input_index].rank() == shape.rank();
        for (size_t dimension = 0; dimension < shape.rank(); ++dimension)
        {
            if (shape[dimension] == 0)
            {
                all_inputs_are_4d = false;
                break;
            }
            if (shape[dimension] > 0)
            {
                continue;
            }
            if (!has_configured_shape || configured_shapes[input_index][dimension] <= 0)
            {
                all_inputs_are_4d = false;
                break;
            }
            shape[dimension] = configured_shapes[input_index][dimension];
        }
        if (!all_inputs_are_4d)
        {
            break;
        }
        input_shapes.emplace_back(shape);
    }
    if (all_inputs_are_4d)
    {
        config.setInputShapes(std::move(input_shapes));
    }
}

void IModelImpl::buildBackendRuntimeFromFile(const std::string &model_file)
{
    ValidateModelConfig(*this, modelConfig());
    auto new_backend = createBackendRuntime(modelConfig().runtime().backend());
    if (!new_backend)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Failed to create backend runtime");
    }
    new_backend->setLogLevel(logLevel());
    auto temp_config = std::make_unique<IModelConfig>(modelConfig());
    new_backend->load(model_file, *temp_config, name());
    syncModelConfigFromBackendRuntime(*temp_config, *new_backend);

    config_          = std::move(temp_config);
    backend_runtime_ = std::move(new_backend);
    onnx_program_.reset();
    onnx_manifest_.clear();
}

std::uintptr_t IModelImpl::resolveExecutionStream(const std::uintptr_t stream_override)
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    return backend_runtime_->resolveExecutionStream(stream_override);
}

void IModelImpl::execute(std::span<const irt::BufferView> buffers, const irt::ExecuteOptions options)
{
    if (!backend_runtime_)
    {
        throw irt::Exception(Status::INVALID_OPERATION, "Backend runtime is not initialized");
    }
    backend_runtime_->execute(buffers, options);
}

void IModelImpl::buildNetwork(nvinfer1::INetworkDefinition *, const WeightsMap &)
{
    throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED, "No TensorRT network definition for %s", name().c_str());
}

void IModelImpl::buildGraph(GraphBuilder &, const WeightsMap &)
{
    throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED, "No portable graph definition for %s", name().c_str());
}

void IModelImpl::buildPortable(const std::string &weights_file, const std::filesystem::path &cache_dir,
                               irt::util::ManifestEntries manifest)
{
    ValidateModelConfig(*this, modelConfig());
    auto program = [&]
    {
        auto weights = loadWeightStore(std::u8string(weights_file.begin(), weights_file.end()));
        normalizeWeights(weights);
        GraphBuilder graph(name());
        buildGraph(graph, weights.view());
        return std::make_shared<const std::string>(graph.serialize());
    }();
    loadPortable(program, cache_dir);
    onnx_program_  = std::move(program);
    onnx_manifest_ = std::move(manifest);
}

void IModelImpl::loadPortable(const std::shared_ptr<const std::string> &program, const std::filesystem::path &cache_dir)
{
    auto backend = createBackendRuntime(modelConfig().runtime().backend());
    backend->setLogLevel(logLevel());
    auto  cfg     = std::make_unique<IModelConfig>(modelConfig());
    auto *runtime = dynamic_cast<OnnxMemoryRuntime *>(backend.get());
    if (!runtime)
        throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED, "Backend cannot load an in-memory ONNX graph");
    runtime->loadOnnx(program, *cfg, name(), cache_dir);
    for (size_t i = 0; i < cfg->inputShapes().size(); ++i)
    {
        const auto &key = cfg->inputTensorNames().at(i);
        if (runtime->isInputBatchDynamic(key))
            runtime->setTensorShape(key, cfg->inputShapes()[i]);
    }
    syncModelConfigFromBackendRuntime(*cfg, *runtime);
    config_          = std::move(cfg);
    backend_runtime_ = std::move(backend);
}
void IModelImpl::build(const std::string &weights_file)
{
    if (!usesTensorRTBackend())
    {
        if (isModelWeightsFile(weights_file))
        {
            if (!supportsPortableGraph())
                throw Exception(Status::ERROR_NOT_IMPLEMENTED, "No portable graph for %s", name().c_str());
            buildPortable(weights_file, {}, portableManifest(*this, weights_file));
        }
        else
            buildBackendRuntimeFromFile(weights_file);
        return;
    }

    ValidateModelConfig(*this, modelConfig());

    auto &trt_params = trtParams();
    if (trt_params.logger == nullptr)
    {
        initLogger();
    }

    LOG_INFO(*trt_params.logger) << "Loading weights file: " << weights_file << std::endl;
    auto weights = priv::loadWeightStore(std::u8string(weights_file.begin(), weights_file.end()));
    normalizeWeights(weights);
    const auto weights_map = weights.view();

    const auto previous_build_variant = build_variant_;
    const auto requested_build_variant = isFeatureOnlyConfig() ? BuildVariant::Feature : BuildVariant::Primary;
    build_variant_                    = requested_build_variant;
    try
    {
        std::optional<GraphBuilder> graph;
        buildRuntimeFromWeights(weights_file,
                                [&](nvinfer1::INetworkDefinition *network)
                                {
                                    if (supportsPortableGraph())
                                        buildGraph(graph.emplace(name(), network), weights_map);
                                    else
                                        buildNetwork(network, weights_map);
                                });
        tensorRTBackend().setFeatureOnly(requested_build_variant == BuildVariant::Feature);
    }
    catch (...)
    {
        build_variant_ = previous_build_variant;
        throw;
    }
    build_variant_ = previous_build_variant;
}

void IModelImpl::save(const std::string &engine_file)
{
    if (!usesTensorRTBackend())
    {
        if (!onnx_program_)
            throw irt::Exception(Status::INVALID_OPERATION, "No generated ONNX graph to save");
        auto path = std::filesystem::u8path(engine_file);
        if (path.extension() != ".onnx")
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Expected .onnx output");
        auto sidecar = portableSidecar(path);
        if (std::filesystem::exists(path)
            && !irt::util::manifestValueEquals(irt::util::loadJsonManifest(sidecar), "kind", "inferrt_onnx"))
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Refusing to overwrite unowned ONNX: %s",
                                 engine_file.c_str());
        if (path.has_parent_path())
            std::filesystem::create_directories(path.parent_path());
        auto staged = path;
        staged += ".tmp";
        auto metadata = sidecar;
        metadata += ".tmp";
        std::ofstream file(staged, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(onnx_program_->data(), onnx_program_->size());
        file.close();
        irt::util::writeJsonManifest(metadata, onnx_manifest_);
        std::filesystem::rename(staged, path);
        std::filesystem::rename(metadata, sidecar);
        return;
    }

    auto &trt_params = trtParams();
    if (trt_params.logger == nullptr)
    {
        initLogger();
    }
    const std::string resolved_engine_file
        = irt::util::resolveOutputFilePath(engine_file, {}, engineExtension()).string();
    LOG_INFO(*trt_params.logger) << "Saving TensorRT engine to: " << resolved_engine_file << std::endl;
    saveRuntimeToFile(resolved_engine_file);
    writeEngineManifest(*this, {}, resolved_engine_file);
}

void IModelImpl::load(const std::string &engine_file)
{
    if (!usesTensorRTBackend())
    {
        buildBackendRuntimeFromFile(engine_file);
        return;
    }

    if (engine_file.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "engine_file must not be empty when loading");
    }

    ValidateModelConfig(*this, modelConfig());
    loadRuntimeFromFile(irt::util::ensureFileExtension(engine_file, engineExtension()).string());
    tensorRTBackend().setFeatureOnly(isFeatureOnlyConfig());
}

/**
 * @brief 优先加载已有 engine，失败时回退到重新构建。
 * @param weights_file 权重文件路径。
 */
void IModelImpl::buildOrLoad(const std::string &weights_file)
{
    if (!usesTensorRTBackend())
    {
        if (!isModelWeightsFile(weights_file))
        {
            buildBackendRuntimeFromFile(weights_file);
            return;
        }
        if (!supportsPortableGraph())
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "No portable graph for %s", name().c_str());
        auto file = std::filesystem::u8path(weights_file);
        file.replace_extension(".onnx");
        auto cache    = file.parent_path() / ".ov_cache";
        auto stored   = irt::util::loadJsonManifest(portableSidecar(file));
        auto manifest = portableManifest(*this, weights_file, stored);
        if (std::filesystem::exists(file))
        {
            if (!irt::util::manifestValueEquals(stored, "kind", "inferrt_onnx"))
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Unowned ONNX already exists: %s",
                                     file.string().c_str());
            auto compatible = std::all_of(manifest.begin(), manifest.end(),
                                          [&](const auto &field)
                                          {
                                              return field.first == "weights_size" || field.first == "weights_mtime"
                                                  || irt::util::manifestValueEquals(stored, field.first, field.second);
                                          });
            if (compatible)
            {
                std::ifstream f(file, std::ios::binary | std::ios::ate);
                const auto    size = f.tellg();
                if (size <= 0 || size > INT32_MAX)
                    throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid cached ONNX size");
                auto program = std::make_shared<std::string>(size_t(size), '\0');
                f.seekg(0);
                f.read(program->data(), size);
                if (!f)
                    throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Incomplete cached ONNX");
                loadPortable(program, cache);
                if (!irt::util::manifestMatches(stored, manifest)) irt::util::writeJsonManifest(portableSidecar(file), manifest);
                onnx_program_  = std::move(program);
                onnx_manifest_ = std::move(manifest);
                return;
            }
        }
        buildPortable(weights_file, cache, std::move(manifest));
        save(file.string());
        return;
    }

    ValidateModelConfig(*this, modelConfig());

    auto &trt_params = trtParams();
    if (trt_params.logger == nullptr)
    {
        initLogger();
    }

    const std::string engine_file = BuildEngineFileName(*this, weights_file);

    std::ifstream file(engine_file);
    bool          engine_exists = file.good();
    file.close();

    if (engine_exists && engineManifestMatches(*this, weights_file, engine_file))
    {
        LOG_INFO(*trt_params.logger) << "Found existing engine file: " << engine_file << ", loading..." << std::endl;
        try
        {
            load(engine_file);
            return;
        }
        catch (const std::exception &e)
        {
            LOG_WARN(*trt_params.logger) << "Failed to load engine: " << e.what() << std::endl;
            LOG_INFO(*trt_params.logger) << "Will rebuild engine from weights file: " << weights_file << std::endl;
        }
    }
    else if (engine_exists)
    {
        LOG_INFO(*trt_params.logger) << "Engine manifest mismatch or missing, rebuilding: " << engine_file << std::endl;
    }

    LOG_INFO(*trt_params.logger) << "Building engine from weights file: " << weights_file << std::endl;
    build(weights_file);

    try
    {
        save(engine_file);
        writeEngineManifest(*this, weights_file, engine_file);
    }
    catch (const std::exception &e)
    {
        LOG_WARN(*trt_params.logger) << "Failed to save engine: " << e.what() << std::endl;
    }
}

} // namespace irt::model::priv
