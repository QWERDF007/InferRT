#pragma once

#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <inferrt/search/RoiSearch.hpp>

namespace irt::search {

struct FlatIndex
{
    FaissBackend backend{FaissBackend::CPU};
};

/// Exact search over independently encoded BGR crops. Each add commits all rows or none.
class INFERRT_SEARCH_API RoiGallery
{
public:
    class Query
    {
        friend class RoiGallery;
        std::string signature_;
        std::vector<float> values_;
    };

    explicit RoiGallery(std::shared_ptr<features::ImageFeatureEncoder> encoder, FlatIndex index = {});
    ~RoiGallery();
    void add(const cv::Mat &image, std::span<const cv::Rect> boxes, std::span<const int64_t> ids);
    Query encode(const cv::Mat &sample) const;
    std::vector<RoiSearchResult> search(const Query &query, int top_k = 5) const;
    std::vector<RoiSearchResult> search(const cv::Mat &sample, int top_k = 5) const;
    std::vector<std::vector<RoiSearchResult>> searchBatch(std::span<const cv::Mat> samples, int top_k = 5) const;
    size_t size() const noexcept;
    const features::ImageFeatureEncoder &encoder() const noexcept;
    void save(const std::filesystem::path &path) const;
    void load(const std::filesystem::path &path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace irt::search
