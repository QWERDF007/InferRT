#include <inferrt/task/Task.hpp>

#include <algorithm>
#include <climits>
#include <cmath>

namespace irt {
namespace {
void require(bool ok, const char *message)
{
    if (!ok)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, message);
}

cv::Rect clampDetectionRect(const cv::Rect2f &b, int cols, int rows)
{
    require(cols > 0 && rows > 0, "Frame must be non-empty");
    require(std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.width) && std::isfinite(b.height)
                && b.x >= 0.f && b.y >= 0.f && b.width > 0.f && b.height > 0.f
                && b.x + b.width <= static_cast<float>(cols) && b.y + b.height <= static_cast<float>(rows),
            "Invalid detection");

    const int x0 = std::clamp(cvFloor(b.x), 0, cols - 1);
    const int y0 = std::clamp(cvFloor(b.y), 0, rows - 1);
    const int x1 = std::clamp(cvCeil(b.x + b.width), x0 + 1, cols);
    const int y1 = std::clamp(cvCeil(b.y + b.height), y0 + 1, rows);
    return cv::Rect(cv::Point(x0, y0), cv::Point(x1, y1));
}
} // namespace

struct Task::State
{
    std::shared_ptr<Detector>                      detector;
    std::shared_ptr<features::ImageFeatureEncoder> encoder;
    std::shared_ptr<search::RoiGallery>            gallery;
    bool                                           crop{false};
    int                                            k{0};
};

Task::Task()
    : state_(std::make_shared<State>())
{
}

Task::Task(std::shared_ptr<const State> state) noexcept
    : state_(std::move(state))
{
}

Task::~Task() = default;

Task Task::detect(std::shared_ptr<Detector> detector) const
{
    require(!state_->detector && detector, "Expected a detector at the start of a task");
    auto next      = std::make_shared<State>(*state_);
    next->detector = std::move(detector);
    return Task(std::move(next));
}

Task Task::crop() const
{
    require(state_->detector && !state_->crop, "Crop must follow detection");
    auto next  = std::make_shared<State>(*state_);
    next->crop = true;
    return Task(std::move(next));
}

Task Task::encode(std::shared_ptr<features::ImageFeatureEncoder> encoder) const
{
    require(state_->crop && !state_->encoder && encoder, "Encode must follow crop");
    auto next     = std::make_shared<State>(*state_);
    next->encoder = std::move(encoder);
    return Task(std::move(next));
}

Task Task::search(std::shared_ptr<search::RoiGallery> gallery, int top_k) const
{
    require(state_->encoder && !state_->gallery && gallery && top_k > 0,
            "Expected gallery and positive top_k after encode");
    require(state_->encoder.get() == &gallery->encoder(), "Use the gallery encoder for this task");
    auto next     = std::make_shared<State>(*state_);
    next->gallery = std::move(gallery);
    next->k       = top_k;
    return Task(std::move(next));
}

const Detector &Task::detector() const
{
    require(bool(state_->gallery), "Incomplete detection and retrieval task");
    return *state_->detector;
}

search::RoiGallery::Snapshot Task::gallerySnapshot() const
{
    require(bool(state_->gallery), "Incomplete detection and retrieval task");
    return state_->gallery->snapshot();
}

std::string Task::explain() const
{
    const auto  det          = detector().executionSummary();
    const auto &enc          = *state_->encoder;
    const auto  enc_sum      = enc.executionSummary();
    const auto  snap         = gallerySnapshot();
    const char *det_transfer = det.input_memory == "device" ? "host->device" : "host";
    const char *enc_transfer = enc_sum.input_memory == "device" ? "host->device" : "host";
    const char *idx_backend  = state_->gallery->backend() == search::FaissBackend::GPU ? "gpu" : "cpu";
    return "[detect] " + formatExecutionSummary(det, {}, det_transfer, "cache") + "\n"
         + "[crop] format=BGR clamp=half_open_bounds\n"
         + "[encode] " + formatExecutionSummary(enc_sum, enc.featureName(), enc_transfer, "repr") + "\n"
         + "[search] index=flat_ip backend=" + idx_backend
         + " gallery_items=" + std::to_string(snap.size())
         + " top_k=" + std::to_string(state_->k);
}

Task::Result Task::run(const cv::Mat &image) const
{
    return std::move(runBatch({&image, 1}).front());
}

std::vector<Task::Result> Task::runBatch(std::span<const cv::Mat> frames) const
{
    auto snap = gallerySnapshot();
    if (frames.empty())
        return {};
    return retrieve(frames, state_->detector->detectBatch(frames), snap);
}

std::vector<Task::Result> Task::retrieve(std::span<const cv::Mat> frames, std::vector<Detections> detections) const
{
    return retrieve(frames, std::move(detections), gallerySnapshot());
}

std::vector<Task::Result> Task::retrieve(std::span<const cv::Mat> frames, std::vector<Detections> detections,
                                         const search::RoiGallery::Snapshot &snapshot) const
{
    require(state_->gallery && frames.size() == detections.size(), "Expected one detection list per frame");
    require(snapshot.generationId() != nullptr, "Expected a valid gallery snapshot");
    std::vector<Result>  results(frames.size());
    std::vector<cv::Mat> crops;
    for (size_t i = 0; i < frames.size(); ++i)
    {
        require(!frames[i].empty(), "Detection frame must be non-empty");
        for (auto &d : detections[i])
        {
            const cv::Rect rect = clampDetectionRect(d.box, frames[i].cols, frames[i].rows);
            crops.push_back(frames[i](rect));
            results[i].push_back({std::move(d), rect, {}});
        }
    }
    if (crops.empty())
        return results;

    auto   rows  = state_->gallery->searchBatch(snapshot, crops, state_->k);
    size_t index = 0;
    for (auto &frame : results)
        for (auto &object : frame) object.hits = std::move(rows.at(index++));
    return results;
}

} // namespace irt
