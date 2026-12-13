#include <inferrt/features/FeatureConfig.hpp>
#include <inferrt/core/Exception.hpp>
#include <inferrt/util/String.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/ModelFactory.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <limits>

namespace irt::features {
model::ModelRuntime defaultFeatureRuntime()
{
#if INFERRT_BUILD_TENSORRT
    return {};
#elif INFERRT_BUILD_ONNX
    return {model::ModelRuntime::Backend::ONNXRuntime, model::ModelRuntime::Device::CPU};
#else
    return {model::ModelRuntime::Backend::OpenVINO, model::ModelRuntime::Device::CPU};
#endif
}

namespace fs = std::filesystem;
namespace {
void l2Normalize(float *values, size_t count)
{
    float sum_sq = 0.0f;
    for (size_t i = 0; i < count; ++i)
    {
        sum_sq += values[i] * values[i];
    }
    if (sum_sq <= 0.0f)
    {
        return;
    }

    const float inv_norm = 1.0f / std::sqrt(sum_sq);
    for (size_t i = 0; i < count; ++i)
    {
        values[i] *= inv_norm;
    }
}

/**
 * @brief 对特征向量做 L1 归一化。
 */
void l1Normalize(float *values, size_t count)
{
    float sum_abs = 0.0f;
    for (size_t i = 0; i < count; ++i)
    {
        sum_abs += std::abs(values[i]);
    }
    if (sum_abs <= 0.0f)
    {
        return;
    }

    const float inv_norm = 1.0f / sum_abs;
    for (size_t i = 0; i < count; ++i)
    {
        values[i] *= inv_norm;
    }
}

} // namespace

bool isImageFile(const fs::path &path)
{
    if (!path.has_extension())
    {
        return false;
    }

    const std::string ext = util::toLower(path.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

std::vector<fs::path> collectGalleryImages(const fs::path &gallery_dir) try
{
    if (!fs::exists(gallery_dir) || !fs::is_directory(gallery_dir))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery directory does not exist: %s",
                             gallery_dir.string().c_str());
    }

    // 递归扫描后统一转为绝对路径，保证同一图库在不同工作目录下生成稳定的建库顺序。
    std::vector<fs::path> images;
    for (const auto &entry : fs::recursive_directory_iterator(gallery_dir))
    {
        if (!entry.is_regular_file())
        {
            continue;
        }
        if (isImageFile(entry.path()))
        {
            images.push_back(fs::absolute(entry.path()));
        }
    }

    std::sort(images.begin(), images.end());
    if (images.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "No images found under gallery directory: %s",
                             gallery_dir.string().c_str());
    }
    return images;
}
catch (const fs::filesystem_error &e)
{
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot scan gallery %s: %s", gallery_dir.string().c_str(), e.what());
}

std::filesystem::path normalizeImageFilePath(const std::filesystem::path &image_path, const char *owner_name)
{
    const std::string owner = owner_name == nullptr ? "FeatureSearch" : owner_name;
    if (image_path.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s image path must not be empty", owner.c_str());
    }

    std::error_code ec;
    if (!fs::is_regular_file(image_path, ec))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s image path does not exist: %s", owner.c_str(),
                             image_path.string().c_str());
    }
    if (!isImageFile(image_path))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported %s image file: %s", owner.c_str(),
                             image_path.string().c_str());
    }
    auto absolute = fs::absolute(image_path, ec);
    if (ec) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot resolve %s: %s", image_path.string().c_str(), ec.message().c_str());
    return absolute;
}

bool usesTensorRtModelBackend(const FeatureExtractionConfig &config) noexcept
{
    return config.model_runtime.backend() == irt::model::ModelRuntime::Backend::TensorRT;
}

void validateFeatureExtractionConfig(FeatureExtractionConfig &config, const char *owner_name)
{
    const char *owner = owner_name == nullptr ? "FeatureSearch" : owner_name;

    config.model_runtime.validate();
#if INFERRT_BUILD_TENSORRT
    if (!model::isSupportedModel(config.model_name))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported model: %s", config.model_name.c_str());
#else
    if (config.model_name.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "%s graph identity must not be empty", owner);
    if (!config.model_runtime.isCpu() || config.preprocess_backend == PreprocessBackend::CUDA)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "%s requires CPU inference and preprocessing in this build", owner);
#endif

    switch (config.preprocess_backend)
    {
    case PreprocessBackend::CPU:
        if (config.preprocess.backend == irt::PreprocessBackend::CUDA)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "%s selects CUDA PreprocessSpec with a CPU preprocessing backend", owner);
        }
        break;
    case PreprocessBackend::CUDA:
        // The public feature selector is the source of truth.  Materialize it
        // in the shared spec so manifests and all extractors observe the same
        // execution backend even when callers leave the low-level field at its
        // default value.
        config.preprocess.backend = irt::PreprocessBackend::CUDA;
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported %s preprocessing backend", owner);
    }

    // Geometry may be deferred until the model descriptor is loaded, but all
    // remaining preprocessing semantics must already be a valid contract.
    config.preprocess.validate(false);
    switch (config.model_precision)
    {
    case irt::model::ModelPrecision::FP32:
    case irt::model::ModelPrecision::FP16:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported %s model precision", owner);
    }

    switch (config.norm)
    {
    case FeatureNorm::None:
    case FeatureNorm::L1:
    case FeatureNorm::L2:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported %s feature norm", owner);
    }

    if (config.model_batch_size == 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s model batch size must be positive", owner);
    }
    if (config.model_batch_size > static_cast<size_t>(std::numeric_limits<int>::max()))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s model batch size is too large", owner);
    }
}


const char *featureNormName(FeatureNorm norm) noexcept
{
    switch (norm)
    {
    case FeatureNorm::None:
        return "none";
    case FeatureNorm::L1:
        return "l1";
    case FeatureNorm::L2:
        return "l2";
    }
    return "unknown";
}

void normalizeFeature(float *values, size_t count, FeatureNorm norm)
{
    switch (norm)
    {
    case FeatureNorm::None:
        return;
    case FeatureNorm::L1:
        l1Normalize(values, count);
        return;
    case FeatureNorm::L2:
        l2Normalize(values, count);
        return;
    }

    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported feature norm");
}

void normalizeFeature(std::vector<float> &values, FeatureNorm norm)
{
    normalizeFeature(values.data(), values.size(), norm);
}

} // namespace irt::features
