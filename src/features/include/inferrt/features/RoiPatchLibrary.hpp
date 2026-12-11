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
#include <vector>

namespace irt::features {
struct RoiPatchHit
{
    int64_t roi_id;
    float   score;
};

/** ROI spatial adaptation mode for patch extraction and similarity scoring. */
enum class RoiPatchMethod
{
    Stretch,   ///< Stretch ROI directly to square input canvas (default shape_weight=0).
    Letterbox, ///< Preserve aspect ratio centered on square canvas (default shape_weight=0.25).
    Crop,      ///< Preserve aspect ratio with 48px short edge and 8:1 strip tiling (default shape_weight=0.25).
};

[[nodiscard]] INFERRT_FEATURES_API inline constexpr const char *roiPatchMethodName(RoiPatchMethod method) noexcept
{
    switch (method)
    {
    case RoiPatchMethod::Stretch:
        return "stretch";
    case RoiPatchMethod::Letterbox:
        return "letterbox";
    case RoiPatchMethod::Crop:
        return "crop";
    }
    return "unknown";
}

[[nodiscard]] INFERRT_FEATURES_API inline constexpr float defaultRoiPatchShapeWeight(RoiPatchMethod method) noexcept
{
    return method == RoiPatchMethod::Stretch ? 0.0f : 0.25f;
}

/** Calibration ROI selection strategy when building an FP8 engine or local encoder. */
enum class RoiPatchCalibrationMode
{
    Sampled, ///< Deterministically sample up to max_calibration_samples ROIs.
    All,     ///< Use every ROI supplied to calibrate() or first append().
};

struct RoiPatchCalibrationFrame
{
    cv::Mat                     image;
    std::vector<RoiFeatureItem> items;
};

/** Configuration used when building and caching a TensorRT engine or local encoder from weights (.wts/.safetensors/.pt/.pth). */
struct RoiPatchConfig
{
    std::string             model_name{kDefaultRoiFeatureModelName}; ///< Registered backbone name.
    RoiPatchMethod          method{RoiPatchMethod::Stretch};         ///< ROI spatial adaptation method.
    int                     input_size{80};                          ///< Square crop input edge in pixels (Stretch/Letterbox).
    int                     max_batch{50};                           ///< Max dynamic batch size (1..50).
    model::ModelPrecision   precision{model::ModelPrecision::FP16};  ///< Inference precision (FP32, FP16, or FP8).
    float                   shape_weight{-1.0f};                     ///< Area-IoU penalty weight; <0 selects method default, [0,1] overrides.
    std::filesystem::path   cache_dir{};                             ///< Optional cache directory; empty places beside weights.
    irt::PreprocessBackend  preprocess_backend{irt::PreprocessBackend::CUDA};
    RoiPatchCalibrationMode calibration_mode{RoiPatchCalibrationMode::Sampled}; ///< FP8 calibration sampling mode.
    int                     max_calibration_samples{256};            ///< Max ROIs sampled when calibration_mode is Sampled.
};

/** GPU-resident gallery. ROI coordinates refer to the supplied image; paths are ignored.
 *  Accepts a serialized TensorRT engine (Stretch/Letterbox) or model weights
 *  (.wts/.safetensors/.pt/.pth), automatically building and caching the engine or local encoder. Calls are serial. */
class INFERRT_FEATURES_API RoiPatchLibrary
{
public:
    explicit RoiPatchLibrary(const std::filesystem::path &model_file, int device = 0);
    RoiPatchLibrary(const std::filesystem::path &weights_file, RoiPatchConfig config, int device = 0);
    ~RoiPatchLibrary();
    /// Explicitly calibrate FP8 activation scales from representative frames (no-op for FP16/FP32 or cached engines).
    void                                  calibrate(const std::vector<RoiPatchCalibrationFrame> &frames);
    /// Save the independent FP16/FP8 gallery; the TensorRT engine is not embedded.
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
