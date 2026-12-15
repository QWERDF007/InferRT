#pragma once

#include <inferrt/features/DinoRegionSearch.hpp>
#include <inferrt/features/Export.h>

#include <opencv2/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>

namespace irt::features {

struct RegionGalleryFindOptions
{
    int           top_k{20};
    int64_t       source_id{-1};
    DinoExclusion exclude{DinoExclusion::None};
    int64_t       deadline_ms{0};
};

/// Whole-image DINO region gallery backed by an immutable snapshot index.
class INFERRT_FEATURES_API RegionGallery
{
public:
    using Query = DinoRegionSearch::Query;

    static RegionGallery build(const std::filesystem::path &weights, const std::string &profile_json,
                               std::map<int64_t, std::filesystem::path> images,
                               const std::filesystem::path             &index_dir);
    static RegionGallery open(const std::filesystem::path &weights, const std::string &profile_json,
                              std::map<int64_t, std::filesystem::path> images,
                              const std::filesystem::path             &index_dir);

    RegionGallery(const RegionGallery &)            = delete;
    RegionGallery &operator=(const RegionGallery &) = delete;
    RegionGallery(RegionGallery &&) noexcept;
    RegionGallery &operator=(RegionGallery &&) noexcept;
    ~RegionGallery();

    [[nodiscard]] Query              encode(const cv::Mat &image, cv::Rect2f roi) const;
    [[nodiscard]] DinoSearchResponse find(const Query &query, const RegionGalleryFindOptions &options = {}) const;
    [[nodiscard]] size_t             size() const noexcept;

private:
    struct Impl;
    explicit RegionGallery(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

} // namespace irt::features
