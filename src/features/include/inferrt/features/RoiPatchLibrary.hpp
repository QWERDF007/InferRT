#pragma once
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/features/Export.h>
#include <inferrt/features/RoiFeature.hpp>
#include <inferrt/model/IModelConfig.hpp>
#include <inferrt/ops/HDBSCAN.hpp>
#include <opencv2/core/mat.hpp>

#include <filesystem>
#include <memory>
#include <string>

namespace irt::features {
struct RoiPatchHit
{
    int64_t roi_id;
    float   score;
};

/** Configuration used when building and caching a TensorRT engine from weights (.wts/.safetensors/.pt/.pth). */
struct RoiPatchConfig
{
    std::string           model_name{kDefaultRoiFeatureModelName}; ///< Registered backbone name.
    int                   input_size{80};                        ///< Square crop input edge in pixels.
    int                   max_batch{50};                         ///< Max dynamic batch size (1..50).
    model::ModelPrecision precision{model::ModelPrecision::FP16};///< TensorRT build precision.
    std::filesystem::path cache_dir{};                           ///< Optional engine cache directory; empty places beside weights.
    irt::PreprocessBackend preprocess_backend{irt::PreprocessBackend::CUDA};
};

/** GPU-resident gallery. ROI coordinates refer to the supplied image; paths are ignored.
 *  Accepts a serialized TensorRT engine (exposing CLS and square patch tokens) or model weights
 *  (.wts/.safetensors/.pt/.pth), automatically building and caching the engine for weights inputs. Calls are serial. */
class INFERRT_FEATURES_API RoiPatchLibrary
{
public:
    explicit RoiPatchLibrary(const std::filesystem::path &model_file, int device = 0);
    RoiPatchLibrary(const std::filesystem::path &weights_file, RoiPatchConfig config, int device = 0);
    ~RoiPatchLibrary();
    /// Save the independent FP16 gallery; the TensorRT engine is not embedded.
    void                                  saveIndex(const std::filesystem::path &path) const;
    /// Replace this gallery only after validating its format, engine fingerprint and payload.
    void                                  loadIndex(const std::filesystem::path &path);
    void                                  append(const cv::Mat &image, const std::vector<RoiFeatureItem> &items);
    /// K=1..50; returns up to K samples per ROI, sorted by score with insertion order breaking ties.
    std::vector<std::vector<RoiPatchHit>> search(const cv::Mat &image, const std::vector<RoiFeatureItem> &queries,
                                                 int top_k = 1);
    /** Assignments follow append order; distance is one minus the mean of both directional patch scores. */
    ops::HDBSCANResult                    cluster(const ops::HDBSCANConfig &config);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace irt::features
