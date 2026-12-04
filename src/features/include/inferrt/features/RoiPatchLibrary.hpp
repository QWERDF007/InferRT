#pragma once
#include <inferrt/features/Export.h>
#include <inferrt/features/RoiFeature.hpp>
#include <inferrt/ops/HDBSCAN.hpp>
#include <opencv2/core/mat.hpp>

#include <memory>

namespace irt::features {
enum class PatchStorage
{
    Float16,
    E4M3
};

struct RoiPatchConfig
{
    int          device = 0, batch = 50, grid = 4, candidates = 5;
    float        worst_quarter_weight = .4f;
    bool         letterbox = false; ///< Preserve aspect ratio instead of stretching the ROI to the encoder input.
    PatchStorage storage   = PatchStorage::Float16;
};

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
    RoiPatchLibrary(const std::filesystem::path &engine, size_t capacity, RoiPatchConfig config = {});
    ~RoiPatchLibrary();
    void                                  append(const cv::Mat &image, const std::vector<RoiFeatureItem> &items);
    std::vector<std::vector<RoiPatchHit>> search(const cv::Mat &image, const std::vector<RoiFeatureItem> &queries,
                                                 int top_k = 1);
    /** Assignments follow append order; distance is one minus the mean of both directional patch scores. */
    ops::HDBSCANResult                    cluster(const ops::HDBSCANConfig &config);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace irt::features
