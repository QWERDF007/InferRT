#include <inferrt/vision/CpuImagePreprocessor.hpp>
/**
 * @file ImageFeatureExtractor.cpp
 * @brief 图像特征抽取器实现。
 */

#include "ImageFeatureExtractor.hpp"

#include <inferrt/core/Exception.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <cuda_runtime_api.h>
#    include <inferrt/model/IModel.h>
#    include <inferrt/model/Utils.hpp>
#endif
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <type_traits>
#include <utility>

namespace fs = std::filesystem;

namespace irt::features::priv {

#if INFERRT_BUILD_TENSORRT
using irt::model::checkCuda;
#endif

namespace {

cv::Mat loadImageForPreprocess(const fs::path &path, const irt::PreprocessSpec &spec)
{
    int flags = cv::IMREAD_COLOR;
    switch (spec.src_color)
    {
    case irt::ColorFormat::GRAY:
        flags = cv::IMREAD_GRAYSCALE;
        break;
    case irt::ColorFormat::BGRA:
    case irt::ColorFormat::RGBA:
        flags = cv::IMREAD_UNCHANGED;
        break;
    case irt::ColorFormat::BGR:
    case irt::ColorFormat::RGB:
        flags = cv::IMREAD_COLOR;
        break;
    }

    cv::Mat image = cv::imread(path.string(), flags);
    if (image.empty())
    {
        return image;
    }

    // OpenCV decodes colour images as BGR/BGRA.  Convert the decoded storage
    // to the declared source order before the shared preprocessing routine.
    if (spec.src_color == irt::ColorFormat::RGB && image.channels() == 3)
    {
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    }
    else if (spec.src_color == irt::ColorFormat::RGBA && image.channels() == 4)
    {
        cv::cvtColor(image, image, cv::COLOR_BGRA2RGBA);
    }
    return image;
}


} // namespace

ImageFeatureExtractor::ImageFeatureExtractor(FeatureExtractionConfig config, const fs::path &weights_file,
                                             bool use_preprocess_input_shape)
    : config_(std::move(config))
{
    validateFeatureExtractionConfig(config_, "ImageFeatureExtractor");

    auto model_config = std::make_unique<irt::model::IModelConfig>();
    if (use_preprocess_input_shape && config_.preprocess.input_width > 0 && config_.preprocess.input_height > 0)
        model_config->setInputShape(irt::Shape{1, 3, config_.preprocess.input_height, config_.preprocess.input_width});
    model_config->setFeatureTensorNames({config_.feature_name});
    model_config->setOutputTensorNames({config_.feature_name});
    model_config->setFeatureOnly(true);
    model_config->setRuntime(config_.model_runtime);
    model_config->setPrecision(config_.model_precision);
#if INFERRT_BUILD_TENSORRT
    if (usesTensorRtModelBackend(config_) && config_.model_batch_size > 1)
    {
        const int batch = static_cast<int>(config_.model_batch_size);
        model_config->setDynamicBatchRange(1, batch, batch);
    }

    const std::string runtime_model_name = irt::model::isModelWeightsFile(weights_file) ? config_.model_name : "onnx";
    auto instance = irt::model::CreateModel(runtime_model_name, std::move(model_config));
    if (!instance)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to create model: %s",
                             runtime_model_name.c_str());
    }

    instance->setLogLevel(irt::model::LogLevel::Info);
    instance->buildOrLoad(weights_file.string());
#else
    auto instance = model::CreateBackendRuntime(config_.model_runtime.backend());
    instance->load(weights_file.string(), *model_config, config_.model_name);
#endif
    const auto &runtime = config_.model_runtime;
    plan_ = std::make_shared<model::internal::ImagePlan>(std::move(instance), runtime.isGpu() ? runtime.deviceId() : -1);

    const auto input_tensor_names = plan_->model->ioTensorNames(irt::TensorIOMode::Input);
    if (input_tensor_names.size() != 1)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor model must expose exactly one input tensor");
    }

    input_name_            = input_tensor_names.front();
    const auto input_shape = plan_->model->tensorShape(input_name_);
    const auto input_type  = plan_->model->tensorDataType(input_tensor_names.front());
    if (input_type != irt::TensorDataType::F32)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ImageFeatureExtractor expects float32 input tensor");
    }
    input_shape_ = resolveInputShape(input_shape);
    resolvePreprocessSpec();

    const auto output_tensor_names = plan_->model->ioTensorNames(irt::TensorIOMode::Output);
    if (output_tensor_names.size() != 1)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor model must expose exactly one output tensor");
    }
    output_name_ = output_tensor_names.front();
    if (output_name_ != config_.feature_name)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Requested feature '%s', got output '%s'",
                        config_.feature_name.c_str(), output_name_.c_str());
    output_dims_ = plan_->model->tensorShape(output_name_);
    output_type_ = plan_->model->tensorDataType(output_name_);
    if (output_type_ != irt::TensorDataType::F32)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Expected float feature tensor for %s, got unsupported data type", output_name_.c_str());
    }
    if (output_dims_.rank() <= 0 || output_dims_[0] != input_shape_[0])
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor output must preserve model batch dimension");
    }

    max_batch_size_            = static_cast<size_t>(input_shape_[0]);
    input_height_              = irt::checkedSizeToInt(static_cast<size_t>(input_shape_[2]),
                                                       "Feature input height");
    input_width_               = irt::checkedSizeToInt(static_cast<size_t>(input_shape_[3]),
                                                       "Feature input width");
    input_elements_per_sample_ = input_shape_.elementCount() / max_batch_size_;
    feature_dim_               = checkedSizeToInt(output_dims_.elementCount() / max_batch_size_, "Feature dimension");
#if INFERRT_BUILD_TENSORRT
    if (usesTensorRtModelBackend(config_) || config_.preprocess_backend == PreprocessBackend::CUDA)
    {
        irt::model::setCudaDevice(config_.model_runtime.deviceId());
        device_input_.resize(irt::checkedSizeMul(max_batch_size_, input_elements_per_sample_,
                                                 "Feature device input elements"),
                             irt::TensorDataType::F32);
    }
    if (usesTensorRtModelBackend(config_))
    {
        device_output_.resize(irt::checkedSizeMul(max_batch_size_, feature_dim_,
                                                  "Feature device output elements"),
                              irt::TensorDataType::F32);
    }
#endif
}

ImageFeatureExtractor::~ImageFeatureExtractor()
{
    // The preprocessor borrows the direct model stream. Other sessions may outlive this extractor.
#if INFERRT_BUILD_TENSORRT
    preprocessor_.reset();
#endif
    plan_.reset();
}

int ImageFeatureExtractor::featureDim() const noexcept
{
    return static_cast<int>(feature_dim_);
}

const irt::PreprocessSpec &ImageFeatureExtractor::preprocessSpec() const noexcept
{
    return preprocess_spec_;
}

int ImageFeatureExtractor::inputWidth() const noexcept
{
    return input_width_;
}

int ImageFeatureExtractor::inputHeight() const noexcept
{
    return input_height_;
}

size_t ImageFeatureExtractor::maxBatchSize() const noexcept
{
    return max_batch_size_;
}

const Shape &ImageFeatureExtractor::featureTensorShape() const noexcept
{
    return output_dims_;
}

std::vector<float> ImageFeatureExtractor::extractBatch(const std::vector<fs::path> &image_paths, size_t begin,
                                                       size_t count)
{
    if (count == 0)
    {
        return {};
    }
    if (begin > image_paths.size() || count > image_paths.size() - begin)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature batch range is invalid");
    }
    return extractRows(std::span(image_paths).subspan(begin, count), config_.norm);
}

std::vector<float> ImageFeatureExtractor::extractBatch(std::span<const cv::Mat> images, FeatureNorm norm)
{
    const int channels = colorChannels(preprocess_spec_.src_color);
    for (size_t i = 0; i < images.size(); ++i)
    {
        const auto &image = images[i];
        if (image.empty() || image.dims != 2 || image.type() != CV_8UC(channels))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image %zu must be a nonempty uint8 image with %d channels",
                            i, channels);
    }
    return extractRows(images, norm);
}

template<class Source>
std::vector<float> ImageFeatureExtractor::extractRows(std::span<const Source> images, FeatureNorm norm)
{
    std::vector<float> rows;
    if (images.size() > max_batch_size_)
        rows.reserve(checkedSizeMul(images.size(), feature_dim_, "Feature batch output elements"));
    while (!images.empty())
    {
        const size_t count = std::min(images.size(), max_batch_size_);
        auto data = inferImages(images.first(count)).data;
        if (norm != FeatureNorm::None)
            for (size_t i = 0; i < count; ++i)
                normalizeFeature(data.data() + i * feature_dim_, feature_dim_, norm);
        if (rows.empty() && count == images.size())
            return data;
        rows.insert(rows.end(), data.begin(), data.end());
        images = images.subspan(count);
    }
    return rows;
}

std::vector<float> ImageFeatureExtractor::extractBatch(const std::vector<fs::path> &image_paths,
                                                       const std::vector<size_t>   &indices)
{
    if (indices.empty())
    {
        return {};
    }

    std::vector<fs::path> selected_images;
    selected_images.reserve(indices.size());
    for (const auto index : indices)
    {
        if (index >= image_paths.size())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature batch index is invalid");
        }
        selected_images.push_back(image_paths[index]);
    }
    return extractBatch(selected_images, 0, selected_images.size());
}

FeatureTensorBatch ImageFeatureExtractor::extractFeatureTensorBatch(const std::vector<fs::path> &image_paths,
                                                                    size_t begin, size_t count)
{
    if (count == 0)
    {
        return {};
    }
    if (begin > image_paths.size() || count > image_paths.size() - begin)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature tensor batch range is invalid");
    }
    if (count > max_batch_size_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Feature tensor batch size exceeds model max batch size");
    }

    return inferImages(std::span(image_paths).subspan(begin, count));
}

FeatureTensorBatch ImageFeatureExtractor::extractPreparedTensorBatch(std::vector<float> &input, size_t count)
{
    if (count == 0 || count > max_batch_size_ || input.size() != count * input_elements_per_sample_)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Prepared ROI input shape mismatch");
    PreprocessedBatch batch;
    batch.input_data.swap(input);
    batch.image_sizes.assign(count, ImageSize{input_width_, input_height_});
    try
    {
        auto output = forwardPrepared(batch, count, true);
        batch.input_data.swap(input); // retain caller's capacity for the next batch
        return output;
    }
    catch (...)
    {
        batch.input_data.swap(input);
        throw;
    }
}

FeatureTensorBatch ImageFeatureExtractor::forwardPrepared(PreprocessedBatch &input_batch, size_t count,
                                                          [[maybe_unused]] bool host_input)
{
    model::internal::CudaDeviceScope device(usesTensorRtModelBackend(config_) ? config_.model_runtime.deviceId() : -1);
    const auto output_dims     = setRuntimeBatchSize(count);
    const auto output_elements = output_dims.elementCount();
    const auto expected_elements = irt::checkedSizeMul(count, feature_dim_, "Feature runtime output elements");
    if (output_elements != expected_elements)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Feature output size does not match runtime batch");
    }

    std::vector<float> features(output_elements);
#if INFERRT_BUILD_TENSORRT
    if (usesTensorRtModelBackend(config_))
    {
        std::vector<irt::BufferView> buffers{
            irt::BufferView::fromBytes(device_input_.data(), device_input_.sizeBytes(), irt::MemoryKind::DEVICE,
                                       input_name_),
            irt::BufferView::fromBytes(device_output_.data(), device_output_.sizeBytes(), irt::MemoryKind::DEVICE,
                                       output_name_)};
        const auto stream_handle = plan_->model->resolveExecutionStream();
        const auto stream        = reinterpret_cast<cudaStream_t>(stream_handle);
        if (stream == nullptr)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION,
                                 "TensorRT feature extraction requires a valid CUDA stream");
        }

        if (host_input)
        {
            checkCuda(cudaMemcpyAsync(device_input_.data(), input_batch.input_data.data(),
                                      irt::checkedSizeMul(input_batch.input_data.size(), sizeof(float),
                                                          "Feature H2D bytes"),
                                      cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(H2D input)");
        }
        plan_->model->forwardFeatures(buffers, stream_handle, true);
        checkCuda(cudaMemcpyAsync(features.data(), device_output_.data(),
                                  irt::checkedSizeMul(features.size(), sizeof(float), "Feature D2H bytes"),
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(D2H feature)");
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(feature extraction)");
    }
    else
#endif
    {
        std::vector<irt::BufferView> buffers{
            irt::BufferView::fromBytes(input_batch.input_data.data(),
                                       irt::checkedSizeMul(input_batch.input_data.size(), sizeof(float),
                                                           "Feature host input bytes"),
                                       irt::MemoryKind::HOST, input_name_),
            irt::BufferView::fromBytes(features.data(),
                                       irt::checkedSizeMul(features.size(), sizeof(float),
                                                           "Feature host output bytes"),
                                       irt::MemoryKind::HOST, output_name_)};
        plan_->model->execute(buffers);
    }

    FeatureTensorBatch output;
    output.data           = std::move(features);
    output.dims           = output_dims;
    output.original_sizes = std::move(input_batch.image_sizes);
    return output;
}

Shape ImageFeatureExtractor::resolveInputShape(Shape input_shape)
{
    if (input_shape.rank() != 4 || input_shape[1] <= 0 || input_shape[2] <= 0 || input_shape[3] <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor expects input shape NxCxHxW, got rank %zu", input_shape.rank());
    }

    if (config_.preprocess.input_channels > 0 && input_shape[1] != config_.preprocess.input_channels)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor input channels (%lld) do not match PreprocessSpec (%d)",
                             static_cast<long long>(input_shape[1]), config_.preprocess.input_channels);
    }

    if (input_shape[0] < 0)
    {
        input_shape[0] = static_cast<int32_t>(config_.model_batch_size);
        plan_->model->setTensorShape(input_name_, input_shape);
        return plan_->model->tensorShape(input_name_);
    }

    if (input_shape[0] <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor expects input shape Nx3xHxW, got rank %zu", input_shape.rank());
    }

    const auto runtime_batch = static_cast<size_t>(input_shape[0]);
    if (usesTensorRtModelBackend(config_))
    {
        if (runtime_batch != config_.model_batch_size)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "TensorRT model batch does not match configured model batch size");
        }
        return input_shape;
    }

    if (runtime_batch != 1 || config_.model_batch_size != 1)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Graph backends require dynamic batch to use model batch size %zu; "
                             "export the ONNX/OpenVINO model with dynamic batch",
                             config_.model_batch_size);
    }
    plan_->model->setTensorShape(input_name_, input_shape);
    return plan_->model->tensorShape(input_name_);
}

void ImageFeatureExtractor::resolvePreprocessSpec()
{
    const int model_input_width = irt::checkedSizeToInt(static_cast<size_t>(input_shape_[3]),
                                                        "Feature input width");
    const int model_input_height = irt::checkedSizeToInt(static_cast<size_t>(input_shape_[2]),
                                                         "Feature input height");
    preprocess_spec_ = config_.preprocess;
    if (preprocess_spec_.input_width == 0)
    {
        preprocess_spec_.input_width = model_input_width;
    }
    else if (preprocess_spec_.input_width != model_input_width)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor input width (%d) does not match PreprocessSpec (%d)",
                             model_input_width, preprocess_spec_.input_width);
    }
    if (preprocess_spec_.input_height == 0)
    {
        preprocess_spec_.input_height = model_input_height;
    }
    else if (preprocess_spec_.input_height != model_input_height)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageFeatureExtractor input height (%d) does not match PreprocessSpec (%d)",
                             model_input_height, preprocess_spec_.input_height);
    }
    preprocess_spec_.validate();
    config_.preprocess = preprocess_spec_;
}

#if INFERRT_BUILD_TENSORRT
cudaStream_t ImageFeatureExtractor::preprocessStream() const
{
    return usesTensorRtModelBackend(config_) ? reinterpret_cast<cudaStream_t>(plan_->model->resolveExecutionStream())
                                             : nullptr;
}

void ImageFeatureExtractor::uploadSource(const cv::Mat &image)
{
    model::setCudaDevice(config_.model_runtime.deviceId());
    preprocessor_.upload(image, preprocessStream());
}

void ImageFeatureExtractor::renderDeviceView(cv::Rect roi, cv::Rect content, const std::vector<float> &mask, float keep,
                                             size_t index)
{
    const float *device_mask = keep == 1.f ? nullptr : preprocessor_.uploadMask(mask);
    auto spec            = preprocess_spec_;
    spec.src_color       = ColorFormat::BGR;
    spec.source_channels = 3;
    preprocessor_.renderView(roi, content, spec, device_mask, keep,
                             static_cast<float *>(device_input_.data()) + index * input_elements_per_sample_,
                             input_elements_per_sample_);
}

FeatureTensorBatch ImageFeatureExtractor::extractDeviceBatch(size_t count)
{
    PreprocessedBatch batch;
    if (!usesTensorRtModelBackend(config_))
    {
        batch.input_data.resize(count * input_elements_per_sample_);
        const auto stream = preprocessStream();
        checkCuda(cudaMemcpyAsync(batch.input_data.data(), device_input_.data(),
                                  batch.input_data.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  "Download ROI batch");
        checkCuda(cudaStreamSynchronize(stream), "Wait for ROI batch");
    }
    return forwardPrepared(batch, count, false);
}

#endif

template<class Source>
FeatureTensorBatch ImageFeatureExtractor::inferImages(std::span<const Source> images)
{
    const size_t count = images.size();
    const auto load = [&](size_t index) -> cv::Mat {
        if constexpr (std::is_same_v<Source, cv::Mat>)
            return images[index];
        else
            return loadImageForPreprocess(images[index], preprocess_spec_);
    };
    PreprocessedBatch batch;
    const bool        gpu_preprocess = config_.preprocess_backend == PreprocessBackend::CUDA;
    if (!gpu_preprocess || !usesTensorRtModelBackend(config_))
    {
        batch.input_data.resize(irt::checkedSizeMul(count, input_elements_per_sample_, "Feature preprocess elements"));
    }
    batch.image_sizes.resize(count);

#if INFERRT_BUILD_TENSORRT
    if (gpu_preprocess)
    {
        for (size_t i = 0; i < count; ++i)
        {
            auto image = load(i);
            if constexpr (std::is_same_v<Source, fs::path>)
                if (image.empty())
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to load image: %s", images[i].string().c_str());
            batch.image_sizes[i] = {image.cols, image.rows};
            uploadSource(image);
            preprocessor_.render(preprocess_spec_,
                                 static_cast<float *>(device_input_.data()) + i * input_elements_per_sample_,
                                 input_elements_per_sample_);
        }
        if (!usesTensorRtModelBackend(config_))
        {
            const auto stream = preprocessStream();
            checkCuda(cudaMemcpyAsync(batch.input_data.data(), device_input_.data(),
                                      batch.input_data.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                      "Download prepared feature batch");
            checkCuda(cudaStreamSynchronize(stream), "Wait for host feature batch");
        }
        return forwardPrepared(batch, count, false);
    }

#endif
    // Each CPU partition owns its writer. Failed decodes leave the corresponding size empty.
    cv::parallel_for_(cv::Range(0, irt::checkedSizeToInt(count, "Feature preprocess batch")),
                      [&](const cv::Range &range)
    {
        vision::CpuImagePreprocessor writer(preprocess_spec_);
        for (int offset = range.start; offset < range.end; ++offset)
        {
            const auto index = static_cast<size_t>(offset);
            const auto image = load(index);
            if (image.empty())
                continue;

            batch.image_sizes[index] = ImageSize{image.cols, image.rows};
            writer.write(image, batch.input_data.data() + index * input_elements_per_sample_, input_elements_per_sample_);
        }
    });

    if constexpr (std::is_same_v<Source, fs::path>)
        for (size_t i = 0; i < count; ++i)
            if (batch.image_sizes[i].width == 0)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to load image: %s", images[i].string().c_str());
    return forwardPrepared(batch, count, true);
}

Shape ImageFeatureExtractor::setRuntimeBatchSize(size_t batch_size)
{
    auto dims = input_shape_;
    dims[0] = static_cast<int32_t>(batch_size);
    plan_->model->setTensorShape(input_name_, dims);

    auto output_dims = plan_->model->tensorShape(output_name_);
    if (output_dims.rank() <= 0 || output_dims[0] != dims[0])
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Feature output must preserve runtime batch dimension");
    }
    if (output_dims.rank() != output_dims_.rank()
        || !std::equal(output_dims.dims.begin() + 1, output_dims.dims.end(), output_dims_.dims.begin() + 1))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Feature shape changed with runtime batch");
    return output_dims;
}

} // namespace irt::features::priv
