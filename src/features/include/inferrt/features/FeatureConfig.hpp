#pragma once

#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/features/Export.h>
#include <inferrt/model/IModelConfig.hpp>
#include <filesystem>
#include <string>
#include <vector>

namespace irt::features {

inline constexpr const char *kDefaultFeatureModelName = "resnet18";
inline constexpr const char *kDefaultFeatureLayerName = "layer4";
inline constexpr size_t kDefaultFeatureModelBatchSize = 1;

enum class PreprocessBackend { CPU, GPU };
enum class FeatureNorm { None, L1, L2 };

struct FeatureExtractionConfig
{
    std::string model_name{kDefaultFeatureModelName};
    std::string feature_name{kDefaultFeatureLayerName};
    model::ModelRuntime model_runtime{};
    model::ModelPrecision model_precision{model::ModelPrecision::FP16};
    PreprocessBackend preprocess_backend{PreprocessBackend::CPU};
    PreprocessSpec preprocess{};
    FeatureNorm norm{FeatureNorm::L2};
    size_t model_batch_size{kDefaultFeatureModelBatchSize};
};

INFERRT_FEATURES_API const char *preprocessBackendName(PreprocessBackend backend) noexcept;
INFERRT_FEATURES_API const char *featureNormName(FeatureNorm norm) noexcept;
INFERRT_FEATURES_API bool usesTensorRtModelBackend(const FeatureExtractionConfig &config) noexcept;
INFERRT_FEATURES_API void validateFeatureExtractionConfig(FeatureExtractionConfig &config, const char *owner_name);
INFERRT_FEATURES_API void normalizeFeature(float *values, size_t count, FeatureNorm norm);
INFERRT_FEATURES_API void normalizeFeature(std::vector<float> &values, FeatureNorm norm);
INFERRT_FEATURES_API bool isImageFile(const std::filesystem::path &path);
INFERRT_FEATURES_API std::vector<std::filesystem::path> collectGalleryImages(const std::filesystem::path &directory);
INFERRT_FEATURES_API std::filesystem::path normalizeImageFilePath(const std::filesystem::path &path, const char *owner_name);

} // namespace irt::features
