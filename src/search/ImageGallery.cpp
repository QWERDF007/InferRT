#include "priv/FlatGalleryCore.hpp"

#include <inferrt/search/ImageGallery.hpp>

#include <unordered_set>

namespace irt::search {

struct ImageGallery::Impl : priv::FlatGalleryStore
{
    Impl(std::shared_ptr<features::ImageFeatureEncoder> enc, FlatIndex idx)
        : FlatGalleryStore(std::move(enc), idx, "image_gallery_v1", "image", "ImageGallery")
    {
    }
};

ImageGallery::ImageGallery(std::shared_ptr<features::ImageFeatureEncoder> encoder, FlatIndex index)
    : impl_(std::make_unique<Impl>(std::move(encoder), index))
{
}

ImageGallery::~ImageGallery() = default;

void ImageGallery::add(std::span<const cv::Mat> images, std::span<const int64_t> ids)
{
    if (images.empty() || images.size() != ids.size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected non-empty image batch and one ID per image");
    for (const auto &img : images)
    {
        if (img.empty() || img.dims != 2 || img.type() != CV_8UC3)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected BGR uint8 images");
    }

    std::lock_guard             lock(impl_->writer);
    auto                        current = impl_->active.load();
    std::unordered_set<int64_t> seen(current->ids.begin(), current->ids.end());
    for (const int64_t id : ids)
    {
        if (!seen.insert(id).second)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Duplicate image ID in gallery");
    }
    auto rows = impl_->encoder->extractBatch(images);
    impl_->commitRows(std::move(current), ids, rows);
}

void ImageGallery::add(const cv::Mat &image, int64_t id)
{
    add({&image, 1}, {&id, 1});
}

ImageGallery::Query ImageGallery::encode(const cv::Mat &sample) const
{
    Query q;
    q.signature_ = impl_->encoder->representation();
    q.values_    = impl_->encoder->extract(sample);
    return q;
}

std::vector<ImageSearchResult> ImageGallery::search(const Query &query, int top_k) const
{
    return impl_->searchQuery<ImageSearchResult>(query.signature_, query.values_, top_k);
}

std::vector<ImageSearchResult> ImageGallery::search(const cv::Mat &sample, int top_k) const
{
    return search(encode(sample), top_k);
}

ImageGallery::Snapshot ImageGallery::snapshot() const noexcept
{
    Snapshot snap;
    if (!impl_)
        return snap;
    auto active = impl_->active.load();
    snap.size_  = active ? active->ids.size() : 0U;
    snap.owner_ = impl_.get();
    snap.data_  = std::move(active);
    return snap;
}

std::vector<std::vector<ImageSearchResult>> ImageGallery::searchBatch(std::span<const cv::Mat> samples,
                                                                      int                      top_k) const
{
    return impl_->searchBatch<ImageSearchResult>(samples, top_k);
}

std::vector<std::vector<ImageSearchResult>> ImageGallery::searchBatch(const Snapshot          &snapshot,
                                                                      std::span<const cv::Mat> samples,
                                                                      int                      top_k) const
{
    if (!impl_ || snapshot.owner_ != impl_.get() || !snapshot.data_)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a valid snapshot belonging to this gallery");
    auto typed = std::static_pointer_cast<const priv::FlatGallerySnapshot>(snapshot.data_);
    return impl_->searchBatchOnSnapshot<ImageSearchResult>(typed, samples, top_k);
}

size_t ImageGallery::size() const noexcept
{
    return impl_->size();
}

FaissBackend ImageGallery::backend() const noexcept
{
    return impl_->index.backend;
}

const features::ImageFeatureEncoder &ImageGallery::encoder() const noexcept
{
    return *impl_->encoder;
}

void ImageGallery::save(const std::filesystem::path &path) const
{
    impl_->save(path);
}

void ImageGallery::load(const std::filesystem::path &path)
{
    impl_->load(path);
}

} // namespace irt::search
