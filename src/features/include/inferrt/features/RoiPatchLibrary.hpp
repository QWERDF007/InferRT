#pragma once
#include <inferrt/features/Export.h>
#include <inferrt/features/RoiFeature.hpp>
#include <inferrt/ops/HDBSCAN.hpp>
#include <opencv2/core/mat.hpp>

#include <memory>

namespace irt::features {
struct RoiPatchHit
{
    int64_t roi_id;
    float   score;
};

/** GPU-resident gallery. ROI coordinates refer to the supplied image; paths are ignored.
 *  The engine must expose a CLS vector and a square patch-token grid. Calls are serial. */
class INFERRT_FEATURES_API RoiPatchLibrary
{
public:
    explicit RoiPatchLibrary(const std::filesystem::path &engine, int device = 0);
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
