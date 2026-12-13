/**
 * @file DinoBackbone.cpp
 * @brief 冻结 DINO 骨干适配器实现。
 */

#include "DinoBackbone.hpp"
#include "CudaDeviceScope.hpp"
#include <inferrt/util/FileManifest.hpp>
#include "DinoProfile.hpp"
#include "../ModelShapeAdapter.hpp"

#include <NvInferVersion.h>
#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Version.h>
#include <inferrt/model/IModel.h>
#include <inferrt/model/Utils.hpp>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <new>
#include <utility>

namespace irt::features::priv {

namespace {

std::string dimsToCsv(const nvinfer1::Dims &dims)
{
    std::string result;
    for (int32_t index = 0; index < dims.nbDims; ++index)
    {
        if (index > 0)
        {
            result += ',';
        }
        result += std::to_string(dims.d[index]);
    }
    return result;
}

bool usesTensorRtRuntime(const DinoRegionSearchConfig &config) noexcept
{
    return config.runtime.model_runtime.backend() == irt::model::ModelRuntime::Backend::TensorRT
        && !config.runtime.model_runtime.isCpu();
}

std::string preprocessDescription(const irt::PreprocessSpec &spec)
{
    std::string result;
    result += "bgr8->rgb32f";
    result += ";scale=" + std::to_string(spec.scale);
    for (size_t index = 0; index < spec.mean.size(); ++index)
    {
        result += ";mean" + std::to_string(index) + "=" + std::to_string(spec.mean[index]);
    }
    for (size_t index = 0; index < spec.stddev.size(); ++index)
    {
        result += ";std" + std::to_string(index) + "=" + std::to_string(spec.stddev[index]);
    }
    result += ";resize=linear;letterbox=topleft;pad=mean";
    return result;
}

bool isPatchTokenOutput(const nvinfer1::Dims &dims)
{
    return dims.nbDims == 3 && dims.d[0] > 0 && dims.d[1] > 0 && dims.d[2] > 0;
}

int executionDevice(const DinoRegionSearchConfig &config)
{
    return usesTensorRtRuntime(config) || config.runtime.preprocess_backend == PreprocessBackend::CUDA
               ? config.runtime.model_runtime.deviceId() : -1;
}

} // namespace

DinoBackboneMetadata dinoDescribeBackbone(const DinoRegionSearchConfig &config)
{
    const auto model = irt::model::describePatchTokens(config.model.model_name);
    const int encoder_edge = dinoResolveEncoderEdge(config, model.patch_size);
    return {model.patch_size, model.channels, encoder_edge,
            preprocessDescription(dinoViewPreprocessSpec(encoder_edge, model.patch_size))};
}

DinoBackbone::DinoBackbone(const DinoRegionSearchConfig &config)
    : config_(config)
{
    dinoValidateConfig(config_);

    model::internal::CudaDeviceScope scope(executionDevice(config_));
    const auto metadata = dinoDescribeBackbone(config_);
    const int patch_size = metadata.patch_size;
    const int encoder_edge = metadata.encoder_edge;
    preprocess_spec_ = dinoViewPreprocessSpec(encoder_edge, patch_size);

    constexpr const char *kPatchTokenFeature = "x_norm_patchtokens";

    auto model_config = std::make_unique<irt::model::IModelConfig>();
    model_config->setFeatureTensorNames({kPatchTokenFeature});
    model_config->setOutputTensorNames({kPatchTokenFeature});
    model_config->setFeatureOnly(true);
    model_config->setRuntime(config_.runtime.model_runtime);
    model_config->setPrecision(config_.runtime.model_precision);
    model_config->setDynamicBatchRange(1, static_cast<int>(config_.runtime.model_batch_size),
                                       static_cast<int>(config_.runtime.model_batch_size));
    model_config->setInputShape(irt::Shape{1, 3, encoder_edge, encoder_edge});

    model_ = irt::model::CreateModel(config_.model.model_name, std::move(model_config));
    if (!model_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to create backbone model: %s",
                             config_.model.model_name.c_str());
    }
    model_->setLogLevel(irt::model::LogLevel::Warning);
    if (!std::filesystem::exists(config_.model.weights_file))
    {
        throw irt::Exception(irt::Status::NOT_READY, "Backbone weights file does not exist: %s",
                             config_.model.weights_file.string().c_str());
    }

    signature_.weights_checksum = util::fileChecksum(config_.model.weights_file);
    {
        // Native model builds may publish the same adjacent engine and manifest.
        static std::mutex build_mutex;
        std::lock_guard   lock(build_mutex);
        model_->buildOrLoad(config_.model.weights_file.string());
    }
    if (signature_.weights_checksum != util::fileChecksum(config_.model.weights_file))
        throw Exception(Status::NOT_READY, "DINO weights changed while loading the backbone");

    use_device_buffers_ = usesTensorRtRuntime(config_);
    if (use_device_buffers_ || config_.runtime.preprocess_backend == irt::PreprocessBackend::CUDA)
    {
        irt::model::setCudaDevice(config_.runtime.model_runtime.deviceId());
    }

    const auto input_names = model_->ioTensorNames(irt::TensorIOMode::Input);
    const auto output_names = model_->ioTensorNames(irt::TensorIOMode::Output);
    if (input_names.size() != 1U || output_names.size() != 1U)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Backbone requires exactly one input and one patch-token output");
    }
    input_name_  = input_names.front();
    output_name_ = output_names.front();

    if (model_->tensorDataType(input_name_) != irt::TensorDataType::F32
        || model_->tensorDataType(output_name_) != irt::TensorDataType::F32)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Backbone expects float32 input and output tensors");
    }

    input_shape_ = toTensorRtDims(model_->tensorShape(input_name_));
    if (input_shape_.nbDims != 4 || input_shape_.d[1] != 3 || input_shape_.d[2] <= 0 || input_shape_.d[3] <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Backbone expects NCHW input, got %s",
                             dimsToCsv(input_shape_).c_str());
    }
    if (input_shape_.d[2] % patch_size != 0 || input_shape_.d[3] % patch_size != 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Backbone input %dx%d must be divisible by patch size %d", input_shape_.d[2],
                             input_shape_.d[3], patch_size);
    }

    output_shape_ = toTensorRtDims(model_->tensorShape(output_name_));
    if (!isPatchTokenOutput(output_shape_))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Backbone patch token output must be BxNxD, got %s", dimsToCsv(output_shape_).c_str());
    }
    if (output_shape_.d[2] != metadata.channels)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Backbone patch token dimension mismatch: output has %d channels, expected %d",
                             output_shape_.d[2], metadata.channels);
    }

    max_batch_size_ = static_cast<size_t>(input_shape_.d[0]);
    const auto grid_height = static_cast<int>(input_shape_.d[2]) / patch_size;
    const auto grid_width  = static_cast<int>(input_shape_.d[3]) / patch_size;
    token_count_           = static_cast<size_t>(grid_height) * static_cast<size_t>(grid_width);
    input_elements_per_sample_ = static_cast<size_t>(input_shape_.d[1]) * static_cast<size_t>(input_shape_.d[2])
                               * static_cast<size_t>(input_shape_.d[3]);

    if (static_cast<size_t>(output_shape_.d[1]) != token_count_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Backbone patch token grid mismatch: output has %d tokens, expected %zu",
                             output_shape_.d[1], token_count_);
    }

    signature_.model_name    = config_.model.model_name;
    signature_.runtime       = config_.runtime.model_runtime.toString();
    signature_.precision     = irt::model::modelPrecisionName(config_.runtime.model_precision);
    signature_.input_tensor  = input_name_;
    signature_.output_tensor = output_name_;
    signature_.input_shape   = dimsToCsv(input_shape_);
    signature_.output_shape  = dimsToCsv(output_shape_);
    signature_.extractor_layer = std::string(kPatchTokenFeature) + " (last layer, normalized spatial tokens)";
    signature_.preprocess    = metadata.preprocess;
    signature_.revision      = irt::GetVersionString() + "|trt-" + std::to_string(NV_TENSORRT_MAJOR);
    signature_.patch_size    = patch_size;
    signature_.channels      = metadata.channels;
    signature_.encoder_edge  = encoder_edge;
    signature_.grid_height   = grid_height;
    signature_.grid_width    = grid_width;

    if (config_.runtime.preprocess_backend == irt::PreprocessBackend::CUDA || use_device_buffers_)
        device_input_.resize(max_batch_size_ * input_elements_per_sample_, irt::TensorDataType::F32);
    if (use_device_buffers_)
    {
        device_output_.resize(
            max_batch_size_ * token_count_ * static_cast<size_t>(signature_.channels), irt::TensorDataType::F32);
    }
    host_input_.resize(max_batch_size_ * input_elements_per_sample_);
    host_output_.resize(max_batch_size_ * token_count_ * static_cast<size_t>(signature_.channels));
}

DinoBackbone::~DinoBackbone()
{
    model::internal::CudaDeviceScope scope(executionDevice(config_), model::internal::CudaDeviceScope::Cleanup{});
    image_preprocessor_.reset();
    model_.reset();
    device_input_.reset();
    device_output_.reset();
}

std::vector<DinoFeatureGrid> DinoBackbone::extract(const std::vector<DinoViewRaster> &rasters, size_t *forwards)
{
    std::lock_guard lock(execution_mutex_);
    model::internal::CudaDeviceScope scope(executionDevice(config_));
    const size_t before = forward_count_;
    std::vector<DinoFeatureGrid> grids;
    grids.reserve(rasters.size());
    cv::Mat uploaded_image;
    const auto append = [&](const size_t begin, const size_t count)
    {
        auto chunk = extractChunk(rasters, begin, count, uploaded_image);
        grids.insert(grids.end(), std::make_move_iterator(chunk.begin()), std::make_move_iterator(chunk.end()));
    };

    for (size_t begin = 0; begin < rasters.size(); begin += max_batch_size_)
    {
        const size_t count = std::min(max_batch_size_, rasters.size() - begin);
        try
        {
            append(begin, count);
        }
        catch (const irt::Exception &error)
        {
            if (error.code() != irt::Status::ERROR_OUT_OF_MEMORY || count <= 1U)
            {
                throw;
            }
            const size_t retry_batch = std::max<size_t>(1U, count / 2U);
            for (size_t offset = 0; offset < count; offset += retry_batch)
            {
                append(begin + offset, std::min(retry_batch, count - offset));
            }
        }
        catch (const std::bad_alloc &)
        {
            if (count <= 1U)
            {
                throw;
            }
            const size_t retry_batch = std::max<size_t>(1U, count / 2U);
            for (size_t offset = 0; offset < count; offset += retry_batch)
            {
                append(begin + offset, std::min(retry_batch, count - offset));
            }
        }
    }
    if (forwards)
        *forwards += forward_count_ - before;
    return grids;
}

std::vector<DinoFeatureGrid> DinoBackbone::extractChunk(const std::vector<DinoViewRaster> &rasters,
                                                        const size_t begin, const size_t count, cv::Mat &uploaded_image)
{
    for (size_t index = 0; index < count; ++index)
    {
        const auto &raster = rasters[begin + index];
        if (raster.source.empty() && raster.chw.size() != input_elements_per_sample_)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "View raster element count does not match backbone input");
        }
        if (raster.plan.patch_size != signature_.patch_size
            || raster.plan.grid_height != signature_.grid_height
            || raster.plan.grid_width != signature_.grid_width)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "View geometry does not match backbone patch grid");
        }
    }

    auto input_dims  = input_shape_;
    input_dims.d[0]  = static_cast<int32_t>(count);
    model_->setTensorShape(input_name_, toCoreShape(input_dims));
    const auto runtime_output_dims = toTensorRtDims(model_->tensorShape(output_name_));
    if (runtime_output_dims.nbDims != 3 || runtime_output_dims.d[0] != static_cast<int32_t>(count))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Backbone runtime patch token shape does not preserve batch");
    }

    const auto channel_count = static_cast<size_t>(signature_.channels);
    const auto expected_elements = count * token_count_ * channel_count;

    const bool gpu           = config_.runtime.preprocess_backend == irt::PreprocessBackend::CUDA;
    const auto stream_handle = use_device_buffers_ ? model_->resolveExecutionStream() : 0;
    const auto stream        = reinterpret_cast<cudaStream_t>(stream_handle);
    if (gpu)
        model::setCudaDevice(config_.runtime.model_runtime.deviceId());
    auto spec = dinoViewPreprocessSpec(signature_.encoder_edge, signature_.patch_size);
    for (size_t index = 0; index < count; ++index)
    {
        const auto &raster = rasters[begin + index];
        if (gpu)
        {
            auto *dst = static_cast<float *>(device_input_.data()) + index * input_elements_per_sample_;
            if (raster.source.empty())
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected device view plan");
            if (uploaded_image.data != raster.source.data || uploaded_image.size() != raster.source.size()
                || uploaded_image.step != raster.source.step)
            {
                image_preprocessor_.upload(raster.source, stream);
                uploaded_image = raster.source;
            }
            if (raster.roi.empty())
                model::checkCuda(cudaMemsetAsync(dst, 0, input_elements_per_sample_ * sizeof(float), stream),
                                 "Clear empty DINO view");
            else
                image_preprocessor_.renderView(raster.roi, raster.content, spec, nullptr, 1.f, dst,
                                               input_elements_per_sample_);
            continue;
        }
        std::copy(raster.chw.begin(), raster.chw.end(),
                  host_input_.begin() + static_cast<std::ptrdiff_t>(index * input_elements_per_sample_));
    }

    const auto input_names  = model_->ioTensorNames(irt::TensorIOMode::Input);
    const auto output_names = model_->ioTensorNames(irt::TensorIOMode::Output);

    if (use_device_buffers_)
    {
        if (stream == nullptr)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION, "Backbone requires a valid CUDA stream");
        }
        if (!gpu)
            irt::model::checkCuda(
                cudaMemcpyAsync(device_input_.data(), host_input_.data(),
                                count * input_elements_per_sample_ * sizeof(float), cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync(backbone input)");
        std::vector<irt::BufferView> buffers{
            irt::BufferView::fromBytes(device_input_.data(), device_input_.sizeBytes(), irt::MemoryKind::DEVICE,
                                       input_names.front()),
            irt::BufferView::fromBytes(device_output_.data(), device_output_.sizeBytes(), irt::MemoryKind::DEVICE,
                                       output_names.front())};
        model_->forwardFeatures(buffers, stream_handle, true);
        irt::model::checkCuda(cudaMemcpyAsync(host_output_.data(), device_output_.data(),
                                              expected_elements * sizeof(float), cudaMemcpyDeviceToHost, stream),
                              "cudaMemcpyAsync(backbone output)");
        irt::model::checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(backbone)");
    }
    else
    {
        if (gpu)
        {
            model::checkCuda(
                cudaMemcpyAsync(host_input_.data(), device_input_.data(),
                                count * input_elements_per_sample_ * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "Download DINO views");
            model::checkCuda(cudaStreamSynchronize(stream), "Wait for DINO views");
        }
        std::vector<irt::BufferView> buffers{
            irt::BufferView::fromBytes(host_input_.data(), count * input_elements_per_sample_ * sizeof(float),
                                       irt::MemoryKind::HOST, input_names.front()),
            irt::BufferView::fromBytes(host_output_.data(), expected_elements * sizeof(float), irt::MemoryKind::HOST,
                                       output_names.front())};
        model_->forwardFeatures(buffers, 0, false);
    }
    ++forward_count_;

    std::vector<DinoFeatureGrid> grids;
    grids.reserve(count);
    for (size_t index = 0; index < count; ++index)
    {
        const auto &raster = rasters[begin + index];
        const size_t stride = token_count_ * channel_count;
        grids.push_back(dinoFeatureGrid(raster.plan, signature_.channels,
                                       {host_output_.data() + index * stride, stride}));
    }
    return grids;
}

} // namespace irt::features::priv
