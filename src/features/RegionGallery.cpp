#include <inferrt/features/RegionGallery.hpp>

#include <cmath>
#include <vector>

namespace fs = std::filesystem;

namespace irt::features {

struct RegionGallery::Impl
{
    DinoRegionSearch                         session;
    std::map<int64_t, std::filesystem::path> images;

    Impl(const DinoRegionSearchConfig &config, std::map<int64_t, std::filesystem::path> sources)
        : session(config)
        , images(std::move(sources))
    {
    }

    static std::unique_ptr<Impl> create(const fs::path &weights, const std::string &profile_json,
                                        std::map<int64_t, fs::path> images, const fs::path &index_dir, bool rebuild)
    {
        if (images.empty() || index_dir.empty())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected image paths and an index directory");
        for (auto &[id, path] : images)
        {
            if (id < 0 || path.empty())
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected nonnegative image IDs and nonempty paths");
            path = fs::absolute(path);
        }

        auto config               = dinoConfigFromJson(profile_json);
        config.model.weights_file = fs::absolute(weights);
        auto impl                 = std::make_unique<Impl>(config, std::move(images));
        if (rebuild)
        {
            std::vector<DinoImageItem> items;
            items.reserve(impl->images.size());
            for (const auto &[id, path] : impl->images)
                items.push_back({id, path});
            auto report = DinoRegionSearch::build(items, config, index_dir);
            if (report.ready_with_errors)
                throw Exception(Status::ERROR_INTERNAL, "Published partial gallery with %zu failed images",
                                report.failed_image_count);
        }
        impl->session.loadIndex(index_dir);
        return impl;
    }
};

RegionGallery::RegionGallery(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl))
{
}

RegionGallery::RegionGallery(RegionGallery &&) noexcept            = default;
RegionGallery &RegionGallery::operator=(RegionGallery &&) noexcept = default;
RegionGallery::~RegionGallery()                                    = default;

RegionGallery RegionGallery::build(const fs::path &weights, const std::string &profile_json,
                                   std::map<int64_t, fs::path> images, const fs::path &index_dir)
{
    return RegionGallery(Impl::create(weights, profile_json, std::move(images), index_dir, true));
}

RegionGallery RegionGallery::open(const fs::path &weights, const std::string &profile_json,
                                  std::map<int64_t, fs::path> images, const fs::path &index_dir)
{
    return RegionGallery(Impl::create(weights, profile_json, std::move(images), index_dir, false));
}

RegionGallery::Query RegionGallery::encode(const cv::Mat &image, cv::Rect2f roi) const
{
    if (!impl_)
        throw Exception(Status::INVALID_OPERATION, "Moved-from RegionGallery");
    if (!std::isfinite(roi.x) || !std::isfinite(roi.y) || !std::isfinite(roi.width) || !std::isfinite(roi.height)
        || roi.width <= 0.0f || roi.height <= 0.0f)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected finite positive ROI width and height");
    DinoSearchRoi region;
    region.has_bbox = true;
    region.bbox     = {roi.x, roi.y, roi.x + roi.width, roi.y + roi.height};
    return impl_->session.encode(image, region);
}

DinoSearchResponse RegionGallery::find(const Query &query, const RegionGalleryFindOptions &options) const
{
    if (!impl_)
        throw Exception(Status::INVALID_OPERATION, "Moved-from RegionGallery");
    if (options.top_k <= 0 || options.deadline_ms < 0
        || (options.exclude != DinoExclusion::None && !impl_->images.contains(options.source_id)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT,
                        "Expected positive top_k, nonnegative deadline and valid source_id for exclusion");
    DinoSearchOptions internal_options;
    internal_options.top_k          = options.top_k;
    internal_options.query_image_id = options.source_id;
    internal_options.exclude        = options.exclude;
    internal_options.deadline_ms    = options.deadline_ms;
    internal_options.image_resolver = [this](int64_t id) { return impl_->images.at(id); };
    return impl_->session.search(query, internal_options);
}

size_t RegionGallery::size() const noexcept
{
    return impl_ ? impl_->images.size() : 0U;
}

} // namespace irt::features
