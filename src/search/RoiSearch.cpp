/**
 * @file RoiSearch.cpp
 * @brief ``RoiSearch`` 公共 API 实现。
 */

#include "priv/RoiSearchImpl.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <atomic>
#include <utility>

namespace fs = std::filesystem;

namespace irt::search {

struct RoiSearch::State
{
    explicit State(RoiSearchConfig input)
        : active(std::make_shared<Impl>(std::move(input)))
        , config(active.load()->config())
    {
    }

    std::atomic<std::shared_ptr<Impl>> active;
    const RoiSearchConfig              config;
};

RoiSearch::RoiSearch(RoiSearchConfig config)
    : state_(std::make_unique<State>(std::move(config)))
{
}

RoiSearch::~RoiSearch() = default;

RoiSearch::RoiSearch(RoiSearch &&other) noexcept = default;

RoiSearch &RoiSearch::operator=(RoiSearch &&other) noexcept = default;

void RoiSearch::buildOrLoad(const fs::path &weights_file, const std::vector<RoiSearchItem> &gallery_items,
                            const fs::path &index_file, bool rebuild_index,
                            RoiSearchBuildProgressCallback progress_callback)
{
    auto next = std::make_shared<Impl>(config());
    next->buildOrLoad(weights_file, gallery_items, index_file, rebuild_index, std::move(progress_callback));
    state_->active.store(std::move(next));
}

void RoiSearch::build(const fs::path &weights_file, const std::vector<RoiSearchItem> &gallery_items,
                      const fs::path &index_file, RoiSearchBuildProgressCallback progress_callback)
{
    buildOrLoad(weights_file, gallery_items, index_file, true, std::move(progress_callback));
}

void RoiSearch::load(const fs::path &weights_file, const fs::path &index_file)
{
    auto next = std::make_shared<Impl>(config());
    next->load(weights_file, index_file);
    state_->active.store(std::move(next));
}

std::vector<RoiSearchResult> RoiSearch::search(const fs::path &query_image, const RoiSearchBox &roi, int top_k)
{
    return search(RoiSearchItem{0, query_image, roi}, top_k);
}

std::vector<RoiSearchResult> RoiSearch::search(const RoiSearchItem &query, int top_k)
{
    if (top_k <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");
    auto       current = state_->active.load();
    const auto vector  = current->encode(query);
    return current->searchVector(vector.data(), top_k);
}

features::RoiFeatureWorkStats RoiSearch::featureWorkStats() const noexcept
{
    return state_->active.load()->featureWorkStats();
}

std::vector<RoiSearchResult> RoiSearch::searchByRoiId(int64_t roi_id, int top_k)
{
    auto       current = state_->active.load();
    const auto vector  = current->encodeByRoiId(roi_id);
    return current->searchVector(vector.data(), top_k);
}

RoiSearch::Query::Query(std::shared_ptr<const Representation> source, std::vector<float> feature)
    : representation_(std::move(source))
    , feature_(std::move(feature))
{
}

RoiSearch::Query RoiSearch::encode(const RoiSearchItem &query)
{
    auto current = state_->active.load();
    return {current->representation(), current->encode(query)};
}

RoiSearch::Query RoiSearch::encodeByRoiId(int64_t roi_id) const
{
    auto current = state_->active.load();
    return {current->representation(), current->encodeByRoiId(roi_id)};
}

std::vector<RoiSearchResult> RoiSearch::search(const Query &query, int top_k) const
{
    auto current = state_->active.load();
    if (!current->isReady() || !query.representation_ || *query.representation_ != *current->representation()
        || query.feature_.size() != static_cast<size_t>(current->featureDim()))
        throw Exception(Status::INVALID_OPERATION, "ROI query representation mismatch");
    return current->searchVector(query.feature_.data(), top_k);
}

bool RoiSearch::isReady() const noexcept
{
    return state_ && state_->active.load()->isReady();
}

const RoiSearchConfig &RoiSearch::config() const noexcept
{
    return state_->config;
}

fs::path RoiSearch::indexPath() const
{
    return state_->active.load()->indexPath();
}

std::vector<int64_t> RoiSearch::galleryIds() const
{
    return state_->active.load()->galleryIds();
}

RoiSearch::ExactFeatures RoiSearch::copyExactFeatures() const
{
    return state_->active.load()->copyExactFeatures();
}

int RoiSearch::featureDim() const noexcept
{
    return state_->active.load()->featureDim();
}

fs::path RoiSearch::defaultIndexPath(const fs::path &output_dir, const std::string &model_name,
                                     const std::string &feature_name)
{
    (void)model_name;
    (void)feature_name;
    return irt::util::resolveOutputFilePath({}, output_dir, ".faiss");
}

} // namespace irt::search
