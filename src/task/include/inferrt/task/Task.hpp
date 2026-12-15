#pragma once

#include <inferrt/model/Detector.hpp>
#include <inferrt/search/RoiGallery.hpp>
#include <inferrt/task/Export.h>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt {

struct ObjectMatches
{
    Detection                            detection;
    cv::Rect                             crop;
    std::vector<search::RoiSearchResult> hits;
};

/// Detection and exact crop retrieval. A completed plan owns its detector and gallery.
class INFERRT_TASK_API Task
{
public:
    using Result = std::vector<ObjectMatches>;

    Task();
    Task(const Task &)            = default;
    Task(Task &&) noexcept        = default;
    Task &operator=(const Task &) = default;
    Task &operator=(Task &&) noexcept = default;
    ~Task();

    Task detect(std::shared_ptr<Detector> detector) const;
    Task crop() const;
    Task encode(std::shared_ptr<features::ImageFeatureEncoder> encoder) const;
    Task search(std::shared_ptr<search::RoiGallery> gallery, int top_k = 3) const;

    const Detector                      &detector() const;
    [[nodiscard]] search::RoiGallery::Snapshot gallerySnapshot() const;
    std::string                          explain() const;

    Result              run(const cv::Mat &image) const;
    std::vector<Result> runBatch(std::span<const cv::Mat> frames) const;

    /// Shared continuation for direct inference and engine-delivered detections.
    std::vector<Result> retrieve(std::span<const cv::Mat> frames, std::vector<Detections> detections) const;
    std::vector<Result> retrieve(std::span<const cv::Mat> frames, std::vector<Detections> detections,
                                 const search::RoiGallery::Snapshot &snapshot) const;

private:
    struct State;
    explicit Task(std::shared_ptr<const State> state) noexcept;
    std::shared_ptr<const State> state_;
};

} // namespace irt
