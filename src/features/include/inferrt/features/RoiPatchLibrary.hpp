#pragma once
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/features/Export.h>
#include <inferrt/features/RoiFeature.hpp>
#include <inferrt/model/IModelConfig.hpp>
#include <inferrt/ops/HDBSCAN.hpp>
#include <opencv2/core/mat.hpp>

#include <concepts>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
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
    std::filesystem::path   cache_dir{};                             ///< Optional cache root overriding the user cache.
    irt::PreprocessBackend  preprocess_backend{irt::PreprocessBackend::CUDA};
    RoiPatchCalibrationMode calibration_mode{RoiPatchCalibrationMode::Sampled}; ///< FP8 calibration sampling mode.
    int                     max_calibration_samples{256};            ///< Max ROIs sampled when calibration_mode is Sampled.
};

/** GPU-resident gallery. ROI coordinates refer to the supplied image; paths are ignored.
 *  Accepts a serialized TensorRT engine (Stretch/Letterbox) or model weights
 *  (.wts/.safetensors/.pt/.pth), automatically building and caching the engine or local encoder. Calls on one instance are serialized. */
class INFERRT_FEATURES_API RoiPatchLibrary
{
public:
    explicit RoiPatchLibrary(const std::filesystem::path &model_file, int device = 0);
    RoiPatchLibrary(const std::filesystem::path &weights_file, RoiPatchConfig config, int device = 0);
    ~RoiPatchLibrary();
    /// Calibrate FP8 from weights and representative frames before append. Reject changes to a populated bank.
    /// FP16/FP32 ignore this request. An engine cache never selects calibration samples.
    void calibrate(const std::vector<RoiPatchCalibrationFrame> &frames);
    /// Save the independent FP16/FP8 gallery; the TensorRT engine is not embedded.
    void saveIndex(const std::filesystem::path &path) const;
    /// Replace this gallery only after validating its format, engine fingerprint and payload.
    void loadIndex(const std::filesystem::path &path);
    void append(const cv::Mat &image, const std::vector<RoiFeatureItem> &items);
    void append(const cv::Mat &image, std::span<const cv::Rect2f> boxes, std::span<const int64_t> ids);

    /// Owns immutable device vectors, independent of the frame, encoder and gallery.
    class Query
    {
        friend class RoiPatchLibrary;
        struct Data;

        explicit Query(std::shared_ptr<const Data> data)
            : data_(std::move(data))
        {
        }

        std::shared_ptr<const Data> data_;
    };

    /// Query IDs are ignored. Rows keep input order. An encoder does not need an attached gallery.
    Query                                 encode(const cv::Mat &image, const std::vector<RoiFeatureItem> &queries);
    Query                                 encodeRects(const cv::Mat &image, std::span<const cv::Rect2f> boxes);
    template<class Boxes>
        requires std::constructible_from<std::span<const cv::Rect2f>, const Boxes &>
    Query encode(const cv::Mat &image, const Boxes &boxes)
    {
        return encodeRects(image, std::span<const cv::Rect2f>(boxes));
    }
    /// Reuse on the same device with compatible descriptors and FP8 scales.
    std::vector<std::vector<RoiPatchHit>> search(const Query &query, int top_k = 1);
    /// K=1..50. Returns up to K finite matches per ROI, breaking ties by insertion order.
    /// A row is empty when no candidate has both finite class and refinement scores.
    std::vector<std::vector<RoiPatchHit>> search(const cv::Mat &image, const std::vector<RoiFeatureItem> &queries,
                                                 int top_k = 1);
    /** Assignments follow append order; distance is one minus the mean of both directional patch scores. */
    ops::HDBSCANResult                    cluster(const ops::HDBSCANConfig &config);

private:
    struct Impl;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace irt::features
