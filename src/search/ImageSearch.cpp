/**
 * @file ImageSearch.cpp
 * @brief ``ImageSearch`` 公共 API 的实现与图库/索引路径辅助函数。
 */

#include "priv/ImageSearchImpl.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace irt::search {

FaissBackend defaultFaissBackend() noexcept
{
#if INFERRT_BUILD_TENSORRT
    return FaissBackend::GPU;
#else
    return FaissBackend::CPU;
#endif
}

ImageSearch::ImageSearch(ImageSearchConfig config)
    : impl_(std::make_unique<Impl>(std::move(config)))
{
}

ImageSearch::~ImageSearch() = default;

ImageSearch::ImageSearch(ImageSearch &&other) noexcept = default;

ImageSearch &ImageSearch::operator=(ImageSearch &&other) noexcept = default;

void ImageSearch::buildOrLoad(const fs::path &weights_file, const fs::path &gallery_dir, const fs::path &index_file,
                              bool rebuild_index, ImageSearchBuildProgressCallback progress_callback)
{
    impl_->buildOrLoad(weights_file, gallery_dir, index_file, rebuild_index, std::move(progress_callback));
}

void ImageSearch::build(const fs::path &weights_file, const fs::path &gallery_dir, const fs::path &index_file,
                        ImageSearchBuildProgressCallback progress_callback)
{
    impl_->build(weights_file, gallery_dir, index_file, std::move(progress_callback));
}

void ImageSearch::build(const fs::path &weights_file, const std::vector<ImageSearchItem> &gallery_items,
                        const fs::path &index_file, ImageSearchBuildProgressCallback progress_callback)
{
    impl_->build(weights_file, gallery_items, index_file, std::move(progress_callback));
}

void ImageSearch::buildOrLoad(const fs::path &weights_file, const std::vector<ImageSearchItem> &gallery_items,
                              const fs::path &index_file, bool rebuild_index,
                              ImageSearchBuildProgressCallback progress_callback)
{
    impl_->buildOrLoad(weights_file, gallery_items, index_file, rebuild_index, std::move(progress_callback));
}

void ImageSearch::load(const fs::path &weights_file, const fs::path &index_file)
{
    impl_->load(weights_file, index_file);
}

std::vector<ImageSearchResult> ImageSearch::search(const fs::path &query_image, int top_k)
{
    return impl_->search(query_image, top_k);
}

std::vector<ImageSearchResult> ImageSearch::search(const cv::Mat &image, int top_k) const
{
    return impl_->search(image, top_k);
}

ImageSearch::Query ImageSearch::encode(const cv::Mat &image) const
{
    return impl_->encode(image);
}

ImageSearch::Query ImageSearch::encode(const fs::path &image) const
{
    return impl_->encode(image);
}

std::vector<ImageSearchResult> ImageSearch::search(const Query &query, int top_k) const
{
    return impl_->search(query, top_k);
}

bool ImageSearch::isReady() const noexcept
{
    return impl_ && impl_->isReady();
}

const ImageSearchConfig &ImageSearch::config() const noexcept
{
    return impl_->config();
}

fs::path ImageSearch::indexPath() const
{
    return impl_->indexPath();
}

std::vector<int64_t> ImageSearch::galleryIds() const
{
    return impl_->galleryIds();
}

int ImageSearch::featureDim() const noexcept
{
    return impl_->featureDim();
}

bool ImageSearch::isImageFile(const fs::path &path)
{
    return irt::features::isImageFile(path);
}

std::vector<fs::path> ImageSearch::collectGalleryImages(const fs::path &directory)
{
    return irt::features::collectGalleryImages(directory);
}

fs::path ImageSearch::defaultIndexPath(const fs::path &gallery_dir, const std::string &model_name,
                                       const std::string &feature_name)
{
    (void)model_name;
    (void)feature_name;
    return irt::util::resolveOutputFilePath({}, gallery_dir, ".faiss");
}

} // namespace irt::search
