#pragma once

#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <inferrt/search/ImageSearch.hpp>
#include <inferrt/search/RoiGallery.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt::search {

/// Exact search over whole BGR images. Each add commits all rows or none.
class INFERRT_SEARCH_API ImageGallery
{
public:
    class Query
    {
        friend class ImageGallery;
        std::string        signature_;
        std::vector<float> values_;
    };

    explicit ImageGallery(std::shared_ptr<features::ImageFeatureEncoder> encoder, FlatIndex index = {});
    ~ImageGallery();

    void add(std::span<const cv::Mat> images, std::span<const int64_t> ids);
    void add(const cv::Mat &image, int64_t id);

    Query encode(const cv::Mat &sample) const;
    std::vector<ImageSearchResult>              search(const Query &query, int top_k = 5) const;
    std::vector<ImageSearchResult>              search(const cv::Mat &sample, int top_k = 5) const;
    std::vector<std::vector<ImageSearchResult>> searchBatch(std::span<const cv::Mat> samples, int top_k = 5) const;

    size_t                               size() const noexcept;
    const features::ImageFeatureEncoder &encoder() const noexcept;
    void                                 save(const std::filesystem::path &path) const;
    void                                 load(const std::filesystem::path &path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::search
