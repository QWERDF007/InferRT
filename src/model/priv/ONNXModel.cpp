#include "ONNXModel.hpp"
#include "BuildPrecision.hpp"
#include "TensorRTBackend.hpp"
#include "TensorRTLogScope.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/IModel.h>

#include <memory>
#include <vector>

namespace irt::model {

void ONNXModel::validateTensorRTBuild(const IModelConfig &config)
{
    const auto &shapes  = config.inputShapes();
    const auto &inputs  = config.inputTensorNames();
    const auto &outputs = config.outputTensorNames();

    if (shapes.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "input shapes must not be empty");
    }

    for (size_t i = 0; i < shapes.size(); ++i)
    {
        const auto &shape = shapes[i];
        if (shape.rank() != 4 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "input shape at index %zu must be positive, got N=%lld C=%lld H=%lld W=%lld", i,
                                 static_cast<long long>(shape.rank() > 0 ? shape[0] : 0),
                                 static_cast<long long>(shape.rank() > 1 ? shape[1] : 0),
                                 static_cast<long long>(shape.rank() > 2 ? shape[2] : 0),
                                 static_cast<long long>(shape.rank() > 3 ? shape[3] : 0));
        }
    }

    if (inputs.empty() || outputs.empty())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "input and output tensor names must not be empty");
    }

    if (inputs.size() != shapes.size())
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "input tensor name count (%zu) must match input shape count (%zu)", inputs.size(),
                             shapes.size());
    }

    // Feature extraction selects one existing graph output. Never expose an intermediate layer.
    if (config.featureOnly() && outputs.size() == 1 && outputs == config.featureTensorNames())
        return;
    if (!config.featureTensorNames().empty())
    {
        throw irt::Exception(Status::INVALID_OPERATION,
                             "ONNXModel does not support selecting intermediate feature tensors");
    }

    if (config.featureOnly())
    {
        throw irt::Exception(Status::INVALID_OPERATION, "ONNXModel does not support featureOnly configuration");
    }
}

namespace {

void configureGraph(nvinfer1::IBuilder &builder, nvinfer1::IBuilderConfig &options,
                    nvinfer1::INetworkDefinition &network, const IModelConfig &request)
{
    if (request.featureOnly())
    {
        const auto &name = request.outputTensorNames().front();
        for (int i = network.getNbOutputs(); i-- > 0;)
        {
            auto *output = network.getOutput(i);
            if (name != output->getName())
                network.unmarkOutput(*output);
        }
        if (network.getNbOutputs() != 1)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "ONNX graph does not export '%s'", name.c_str());
    }
    if (!request.dynamicBatch() && !request.featureOnly())
        return;
    if (network.getNbInputs() != 1)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ONNX image encoding requires one input");
    const auto *input = network.getInput(0);
    const auto dims = input->getDimensions();
    if (dims.nbDims != 4 || dims.d[1] <= 0 || dims.d[2] <= 0 || dims.d[3] <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected ONNX NCHW input with fixed C, H and W");
    if (dims.d[0] != -1)
    {
        if (request.dynamicBatch())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "ONNX graph has a fixed batch dimension");
        return;
    }
    IModelConfig profile;
    profile.setInputTensorNames({input->getName()});
    profile.setInputShape(Shape{request.optBatchSize(), dims.d[1], dims.d[2], dims.d[3]});
    profile.setDynamicBatchRange(request.minBatchSize(), request.optBatchSize(), request.maxBatchSize());
    priv::ConfigureDynamicBatchProfile(builder, options, network, profile);
}

void SyncModelMetadataFromEngine(ONNXModel &model)
{
    const auto &current_config = model.modelConfig();
    const int   num_classes    = current_config.numClasses();
    auto        input_shapes   = current_config.inputShapes();
    auto        input_names    = current_config.inputTensorNames();
    auto        output_names   = current_config.outputTensorNames();

    const auto engine_input_names  = model.ioTensorNames(irt::TensorIOMode::Input);
    const auto engine_output_names = model.ioTensorNames(irt::TensorIOMode::Output);

    if (!engine_input_names.empty())
    {
        input_names = engine_input_names;

        std::vector<irt::Shape> engine_input_shapes;
        engine_input_shapes.reserve(input_names.size());
        for (size_t i = 0; i < input_names.size(); ++i)
        {
            const auto &input_name = input_names[i];
            const auto input_shape = model.tensorShape(input_name);
            if (input_shape.rank() >= 3)
            {
                int batch = 1;
                if (input_shape.rank() >= 4 && input_shape[input_shape.rank() - 4] > 0)
                {
                    batch = static_cast<int>(input_shape[input_shape.rank() - 4]);
                }
                else if (i < input_shapes.size() && input_shapes[i].rank() >= 4 && input_shapes[i][0] > 0)
                {
                    batch = static_cast<int>(input_shapes[i][0]);
                }
                const int c = static_cast<int>(input_shape[input_shape.rank() - 3]);
                const int h = static_cast<int>(input_shape[input_shape.rank() - 2]);
                const int w = static_cast<int>(input_shape[input_shape.rank() - 1]);
                if (c > 0 && h > 0 && w > 0)
                {
                    engine_input_shapes.emplace_back(irt::Shape{batch, c, h, w});
                }
            }
        }

        if (engine_input_shapes.size() == input_names.size())
        {
            input_shapes = std::move(engine_input_shapes);
        }
    }

    if (!engine_output_names.empty())
    {
        output_names = engine_output_names;
    }

    auto config = std::make_unique<IModelConfig>();
    config->setNumClasses(num_classes);
    config->setInputShapes(std::move(input_shapes));
    config->setInputTensorNames(std::move(input_names));
    config->setOutputTensorNames(std::move(output_names));
    config->setFeatureTensorNames(current_config.featureTensorNames());
    config->setFeatureOnly(current_config.featureOnly());
    if (current_config.dynamicBatch())
    {
        config->setDynamicBatchRange(current_config.minBatchSize(), current_config.optBatchSize(),
                                     current_config.maxBatchSize());
    }
    config->setRuntime(current_config.runtime());
    config->setPrecision(current_config.precision());
    config->setStrictPrecision(current_config.strictPrecision());
    model.replaceModelConfigWithoutReset(std::move(config));
}

} // namespace

void ONNXModel::buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map)
{
    static_cast<void>(network);
    static_cast<void>(weights_map);
    throw irt::Exception(Status::INVALID_OPERATION, "ONNXModel does not use manual buildNetwork");
}

void ONNXModel::build(const std::string &onnx_file)
{
    using namespace nvinfer1;

    if (!usesTensorRTBackend())
    {
        priv::IModelImpl::build(onnx_file);
        return;
    }

    validateTensorRTBuild(modelConfig());

    auto &trt_params = trtParams();
    if (trt_params.logger == nullptr)
    {
        initLogger();
    }

    LOG_INFO(*trt_params.logger) << "Loading ONNX file: " << onnx_file << std::endl;

    internal::TensorRTLogScope log(trt_params.logger.get());
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(log.logger()));
    if (!builder)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to create InferBuilder");
    }

    if (modelConfig().precision() == ModelPrecision::FP8)
    {
        throw irt::Exception(Status::ERROR_NOT_IMPLEMENTED, "ONNXModel does not support uncalibrated FP8 precision");
    }

#if NV_TENSORRT_MAJOR < 11
    const bool use_fp16 = priv::buildPrecisionPolicy(modelConfig(), true) == PrecisionPolicy::AllowFloat16;
    const auto flags    = use_fp16 ? 0U : 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
#else
    constexpr uint32_t flags = 0U;
#endif
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(flags));
    if (!network)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to create NetworkDefinition");
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, log.logger()));
    if (!parser)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to create ONNX parser");
    }

    if (!parser->parseFromFile(onnx_file.c_str(), static_cast<int>(logLevel())))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to parse ONNX file: %s", onnx_file.c_str());
    }

    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to create BuilderConfig");
    }

#if NV_TENSORRT_MAJOR < 11
    if (use_fp16)
    {
        config->setFlag(BuilderFlag::kFP16);
    }
#endif

    configureGraph(*builder, *config, *network, modelConfig());
    LOG_INFO(*trt_params.logger) << "Building TensorRT engine from ONNX..." << std::endl;
    auto buffer = std::unique_ptr<IHostMemory>(builder->buildSerializedNetwork(*network, *config));
    if (!buffer)
    {
        throw irt::Exception(Status::ERROR_INTERNAL, "Failed to build serialized network from ONNX");
    }

    auto engine = priv::deserializeCudaEngine(buffer->data(), buffer->size(), *trt_params.logger);
    trt_params.context = priv::createTensorRTExecutionContext(engine);
    trt_params.engine = std::move(engine);

    SyncModelMetadataFromEngine(*this);

    LOG_INFO(*trt_params.logger) << "TensorRT engine built successfully from ONNX" << std::endl;
}

void ONNXModel::load(const std::string &engine_file)
{
    if (!usesTensorRTBackend())
    {
        priv::IModelImpl::load(engine_file);
        return;
    }

    priv::IModelImpl::load(engine_file);
    SyncModelMetadataFromEngine(*this);
}

void ONNXModel::buildOrLoad(const std::string &onnx_file)
{
    if (!usesTensorRTBackend())
    {
        priv::IModelImpl::buildOrLoad(onnx_file);
        return;
    }

    validateTensorRTBuild(modelConfig());
    priv::IModelImpl::buildOrLoad(onnx_file);
}

} // namespace irt::model

INFERRT_REGISTER_MODEL(ONNXModel)
