/**
 * @file ImageSearchImpl.cpp
 * @brief 图像检索 PIMPL：模型加载、特征抽取、Faiss 特征库构建/加载与 Top-K 搜索。
 */

#include "ImageSearchImpl.hpp"

#include "FaissSearchCommon.hpp"
#include "FeatureBatches.hpp"
#include "ImageSearchFaissIndex.hpp"

#include <inferrt/features/ImageFeatureEncoder.hpp>

#pragma warning(push)
#pragma warning(disable : 4244)
#include <faiss/Index.h>
#pragma warning(pop)

#include <inferrt/core/Exception.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/Utils.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace irt::search {
namespace {

bool indexExists(const fs::path &path)
{
    std::error_code ec;
    const bool      present = fs::exists(path, ec);
    if (ec)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot access index %s: %s", path.string().c_str(),
                        ec.message().c_str());
    return present;
}

fs::path resolveIndexPath(const fs::path &gallery_dir, const fs::path &index_file)
{
    return irt::util::resolveOutputFilePath(index_file, gallery_dir, ".faiss");
}

fs::path resolveExplicitIndexPath(const fs::path &index_file)
{
    return irt::util::resolveOutputFilePath(index_file, {}, ".faiss");
}

std::vector<ImageSearchItem> normalizeImageItems(const std::vector<ImageSearchItem> &gallery_items)
{
    if (gallery_items.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Image item list must not be empty");
    }

    std::vector<ImageSearchItem> normalized;
    normalized.reserve(gallery_items.size());
    for (const auto &item : gallery_items)
    {
        normalized.push_back(
            ImageSearchItem{item.image_id, features::normalizeImageFilePath(item.image_path, "ImageSearch")});
    }
    return normalized;
}

std::vector<ImageSearchItem> makeImageItemsFromPaths(const std::vector<fs::path> &image_paths)
{
    std::vector<ImageSearchItem> items;
    items.reserve(image_paths.size());
    for (size_t i = 0; i < image_paths.size(); ++i)
    {
        items.push_back(ImageSearchItem{static_cast<int64_t>(i), image_paths[i]});
    }
    return items;
}

std::vector<fs::path> imageItemPaths(const std::vector<ImageSearchItem> &items)
{
    std::vector<fs::path> paths;
    paths.reserve(items.size());
    for (const auto &item : items)
    {
        paths.push_back(item.image_path);
    }
    return paths;
}

std::vector<int64_t> imageItemIds(const std::vector<ImageSearchItem> &items)
{
    std::vector<int64_t> ids;
    ids.reserve(items.size());
    for (const auto &item : items)
    {
        ids.push_back(item.image_id);
    }
    return ids;
}

irt::util::ManifestEntries galleryIdentity(const std::vector<ImageSearchItem> &items, fs::path root)
{
    // Explicit lists have no gallery root: use the first image's directory as their portable anchor.
    root = root.empty() ? items.front().image_path.parent_path() : fs::absolute(root).lexically_normal();
    irt::util::ManifestEntries entries{
        {"image_count", std::to_string(items.size())}
    };
    for (size_t i = 0; i < items.size(); ++i)
    {
        const auto &item     = items[i];
        const auto  path     = item.image_path.lexically_normal();
        auto        relative = path.lexically_relative(root);
        auto        prefix   = "image." + std::to_string(i);
        entries.emplace_back(prefix + ".id", std::to_string(item.image_id));
        entries.emplace_back(prefix + ".path", (relative.empty() ? path : relative).generic_string());
        const auto stamp = util::readFileStamp(path);
        entries.emplace_back(prefix + ".size", std::to_string(stamp.size));
        entries.emplace_back(prefix + ".mtime", std::to_string(stamp.modified.time_since_epoch().count()));
    }
    return entries;
}

irt::util::ManifestEntries searchContract(const ImageSearchConfig &config, const fs::path &weights)
{
    const auto stamp = util::readFileStamp(weights);
    return {
        {                       "kind",                                            "image_search"},
        {                      "model",                                         config.model_name},
        {                    "feature",                                       config.feature_name},
        {               "weights_size",                                std::to_string(stamp.size)},
        {              "weights_mtime", std::to_string(stamp.modified.time_since_epoch().count())},
        {            "model_precision",         model::modelPrecisionName(config.model_precision)},
        {                       "norm",                    features::featureNormName(config.norm)},
        {            "preprocess_spec",          preprocessSemanticFingerprint(config.preprocess)},
        {"preprocess_contract_version",                                kPreprocessContractVersion},
        {              "index_storage",              priv::indexStorageName(config.index_storage)},
        {                 "index_kind",                               priv::indexKindName(config)}
    };
}

void requireFields(const irt::util::ManifestMap &manifest, const irt::util::ManifestEntries &fields)
{
    for (const auto &[key, value] : fields)
        if (!irt::util::manifestValueEquals(manifest, key, value))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch index mismatch: %s; use --rebuild-index",
                            key.c_str());
}

void saveImageSearchManifest(const fs::path &index_path, irt::util::ManifestEntries entries,
                             const ImageSearchConfig &config, const fs::path &gallery_dir)
{
    entries.emplace_back("gallery_dir",
                         gallery_dir.empty() ? "<explicit_path_list>" : fs::absolute(gallery_dir).generic_string());
    entries.emplace_back("model_runtime", config.model_runtime.toString());
    entries.emplace_back("preprocess_backend", features::preprocessBackendName(config.preprocess_backend));
    entries.emplace_back("model_batch_size", std::to_string(config.model_batch_size));
    entries.emplace_back("faiss_backend", priv::faissBackendName(config.faiss_backend));
    if (priv::useCpuDiskIndex(config))
        entries.emplace_back("ivf_data_file", priv::cpuOnDiskIvfDataPath(index_path).filename().generic_string());
    irt::util::writeJsonManifest(irt::util::manifestPathForDataFile(index_path), entries);
}

std::vector<int64_t> loadImageIdsFromManifest(const irt::util::ManifestMap &manifest)
{
    const auto count_text = irt::util::manifestValue(manifest, "image_count");
    if (count_text.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ImageSearch manifest has no image_count");
    }

    size_t image_count{0};
    try
    {
        image_count = static_cast<size_t>(std::stoull(count_text));
    }
    catch (const std::exception &)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid image_count in ImageSearch manifest: %s",
                             count_text.c_str());
    }

    std::vector<int64_t> image_ids;
    image_ids.reserve(image_count);
    for (size_t i = 0; i < image_count; ++i)
    {
        const auto key   = "image." + std::to_string(i) + ".id";
        const auto value = irt::util::manifestValue(manifest, key);
        if (value.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ImageSearch manifest is missing %s",
                                 key.c_str());
        }
        try
        {
            image_ids.push_back(std::stoll(value));
        }
        catch (const std::exception &)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid image ID in ImageSearch manifest: %s",
                                 value.c_str());
        }
    }
    return image_ids;
}

void reportStage(const ImageSearchBuildProgressCallback &callback, ImageSearchBuildStage stage, size_t processed,
                 size_t total)
{
    priv::reportBuildProgress(callback, stage, 0, 0, 0, processed, total);
}

void extractFeaturesToStore(const std::vector<fs::path> &image_paths, irt::features::ImageFeatureEncoder &extractor,
                            priv::FeatureStore &store, const ImageSearchBuildProgressCallback &progress_callback)
{
    const size_t image_count = image_paths.size();
    reportStage(progress_callback, ImageSearchBuildStage::ExtractingFeatures, 0, image_count);

    internal::processFeatureBatches(
        image_count, extractor.maxBatchSize(), extractor.featureDim(),
        [&](size_t begin, size_t count) { return extractor.extractBatch(image_paths, begin, count); },
        [&](size_t begin, size_t count, const std::vector<float> &features)
        { store.writeBatch(begin, count, features); },
        [&](const internal::FeatureBatchProgress &progress)
        {
            priv::reportBuildProgress(progress_callback, ImageSearchBuildStage::ExtractingFeatures,
                                      progress.batch_index, progress.batch_begin, progress.batch_count,
                                      progress.processed_count, progress.total_count);
        });
    store.finishWriting();
}

priv::FaissIndexBundle buildIndexFromStore(const std::vector<ImageSearchItem> &gallery_items,
                                           const fs::path &index_path, const priv::FaissBuildSettings &config,
                                           priv::FeatureStore                     &store,
                                           const ImageSearchBuildProgressCallback &progress_callback)
{
    const size_t item_count = gallery_items.size();
    const size_t total_work = priv::useCpuDiskIndex(config)
                                ? irt::checkedSizeMul(item_count, 2U, "ImageSearch build progress")
                                : item_count;
    reportStage(progress_callback, ImageSearchBuildStage::BuildingIndex, 0, total_work);

    auto load_feature = [&](size_t index)
    {
        return store.read(index);
    };
    auto load_feature_batch = [&](size_t begin, size_t count)
    {
        return store.readBatch(begin, count);
    };
    auto load_feature_index_batch = [&](const std::vector<size_t> &indices)
    {
        return store.readBatch(indices);
    };

    auto built = priv::buildConfiguredFaissIndex(item_count, store.featureDim(), index_path, config, load_feature,
                                                 load_feature_batch, load_feature_index_batch, progress_callback);
    return built;
}

} // namespace

ImageSearch::Impl::Impl(ImageSearchConfig config)
    : config_(std::move(config))
{
    if (config_.faiss_backend == FaissBackend::GPU)
    {
        config_.index_storage = IndexStorage::RAM;
    }
    if (!irt::model::isSupportedModel(config_.model_name))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported model: %s", config_.model_name.c_str());
    }
    if (config_.feature_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "feature name must not be empty");
    }
    features::validateFeatureExtractionConfig(config_, "ImageSearch");
    priv::validateIndexOptions(config_, "ImageSearch");
}

ImageSearch::Impl::~Impl() = default;

void ImageSearch::Impl::buildOrLoad(const fs::path &weights_file, const fs::path &gallery_dir,
                                    const fs::path &index_file, bool rebuild_index,
                                    ImageSearchBuildProgressCallback progress_callback)
{
    auto items = makeImageItemsFromPaths(ImageSearch::collectGalleryImages(gallery_dir));
    buildOrLoadItems(weights_file, gallery_dir, std::move(items), resolveIndexPath(gallery_dir, index_file),
                     rebuild_index, std::move(progress_callback));
}

void ImageSearch::Impl::build(const fs::path &weights_file, const fs::path &gallery_dir, const fs::path &index_file,
                              ImageSearchBuildProgressCallback progress_callback)
{
    buildOrLoad(weights_file, gallery_dir, index_file, true, std::move(progress_callback));
}

void ImageSearch::Impl::buildOrLoad(const fs::path &weights_file, const std::vector<ImageSearchItem> &gallery_items,
                                    const fs::path &index_file, bool rebuild_index,
                                    ImageSearchBuildProgressCallback progress_callback)
{
    buildOrLoadItems(weights_file, {}, normalizeImageItems(gallery_items), resolveExplicitIndexPath(index_file),
                     rebuild_index, std::move(progress_callback));
}

void ImageSearch::Impl::build(const fs::path &weights_file, const std::vector<ImageSearchItem> &gallery_items,
                              const fs::path &index_file, ImageSearchBuildProgressCallback progress_callback)
{
    buildOrLoad(weights_file, gallery_items, index_file, true, std::move(progress_callback));
}

void ImageSearch::Impl::load(const fs::path &weights_file, const fs::path &index_file)
{
    if (index_file.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ImageSearch index_file must not be empty when loading");
    }
    if (!indexExists(index_file))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Index file does not exist: %s",
                             index_file.string().c_str());
    }
    const auto manifest = irt::util::loadJsonManifest(irt::util::manifestPathForDataFile(index_file));
    if (manifest.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing ImageSearch manifest; use --rebuild-index");
    requireFields(manifest, searchContract(config_, weights_file));
    loadIndex(weights_file, index_file, manifest);
}

void ImageSearch::Impl::loadIndex(const fs::path &weights_file, const fs::path &index_file,
                                  const irt::util::ManifestMap &manifest)
{
    auto      loaded = priv::loadConfiguredFaissIndex(index_file, priv::faissBuildSettings(config_));
    const int dim    = static_cast<int>(loaded.index->d);
    auto      ids    = loadImageIdsFromManifest(manifest);
    if (static_cast<faiss::idx_t>(ids.size()) != loaded.index->ntotal)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Index size (%lld) does not match ID mapping size (%zu)",
                             static_cast<long long>(loaded.index->ntotal), ids.size());
    }
    installIndex(weights_file, {}, index_file, std::move(loaded), std::move(ids), dim, {});
}

void ImageSearch::Impl::buildOrLoadItems(const fs::path &weights_file, const fs::path &gallery_dir,
                                         std::vector<ImageSearchItem> gallery_items, const fs::path &index_path,
                                         bool rebuild_index, ImageSearchBuildProgressCallback progress_callback)
{
    auto       expected = searchContract(config_, weights_file);
    const auto gallery  = galleryIdentity(gallery_items, gallery_dir);
    expected.insert(expected.end(), gallery.begin(), gallery.end());
    if (!rebuild_index && indexExists(index_path))
    {
        const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(index_path));
        if (util::manifestMatches(manifest, expected))
        {
            reportStage(progress_callback, ImageSearchBuildStage::LoadingIndex, 0, 1);
            loadIndex(weights_file, index_path, manifest);
            reportStage(progress_callback, ImageSearchBuildStage::LoadingIndex, 1, 1);
            return;
        }
    }
    reportStage(progress_callback, ImageSearchBuildStage::LoadingModel, 0, 1);
    auto extractor = std::make_unique<irt::features::ImageFeatureEncoder>(config_, weights_file);
    reportStage(progress_callback, ImageSearchBuildStage::LoadingModel, 1, 1);

    if (!index_path.parent_path().empty())
    {
        std::error_code ec;
        fs::create_directories(index_path.parent_path(), ec);
        if (ec)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot create index directory %s: %s",
                            index_path.parent_path().string().c_str(), ec.message().c_str());
    }

    const auto         gallery_paths = imageItemPaths(gallery_items);
    const auto         gallery_ids   = imageItemIds(gallery_items);
    priv::FeatureStore feature_store(priv::featureStorePath(index_path), gallery_items.size(), extractor->featureDim());
    extractFeaturesToStore(gallery_paths, *extractor, feature_store, progress_callback);

    auto      built = buildIndexFromStore(gallery_items, index_path, priv::faissBuildSettings(config_), feature_store,
                                          progress_callback);
    const int feature_dim = extractor->featureDim();
    saveImageSearchManifest(index_path, std::move(expected), config_, gallery_dir);
    installIndex(weights_file, gallery_dir, index_path, std::move(built), gallery_ids, feature_dim,
                 std::move(extractor));

    const size_t total_work = priv::useCpuDiskIndex(config_)
                                ? irt::checkedSizeMul(gallery_ids_.size(), 2U, "ImageSearch build progress")
                                : gallery_ids_.size();
    reportStage(progress_callback, ImageSearchBuildStage::BuildingIndex, total_work, total_work);
}

void ImageSearch::Impl::installIndex(const fs::path &weights_file, const fs::path &gallery_dir,
                                     const fs::path &index_path, priv::FaissIndexBundle bundle,
                                     std::vector<int64_t> gallery_ids, int feature_dim,
                                     std::unique_ptr<irt::features::ImageFeatureEncoder> extractor)
{
    if (!bundle.index)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Cannot install an empty ImageSearch index");
    }

    index_.reset();
    faiss_gpu_resources_.reset();
    weights_file_        = weights_file;
    gallery_dir_         = gallery_dir;
    index_path_          = index_path;
    faiss_gpu_resources_ = std::move(bundle.gpu_resources);
    index_               = std::move(bundle.index);
    gallery_ids_         = std::move(gallery_ids);
    extractor_           = std::move(extractor);
    feature_dim_         = feature_dim > 0 ? feature_dim : static_cast<int>(index_->d);
}

std::vector<ImageSearchResult> ImageSearch::Impl::search(const fs::path &query_image, int top_k)
{
    if (!index_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "ImageSearch index is not ready");
    }
    if (top_k <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");
    }
    if (index_->ntotal <= 0)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "ImageSearch index is empty");
    }

    ensureExtractor();
    const auto query_feature = extractor_->extract(query_image);
    const int  result_count  = std::min(top_k, static_cast<int>(index_->ntotal));

    std::vector<faiss::idx_t> indices(result_count);
    std::vector<float>        distances(result_count);
    if (faiss_gpu_resources_)
    {
        irt::model::setCudaDevice(config_.model_runtime.deviceId());
    }
    index_->search(1, query_feature.data(), result_count, distances.data(), indices.data());

    std::vector<ImageSearchResult> results;
    results.reserve(static_cast<size_t>(result_count));
    for (int i = 0; i < result_count; ++i)
    {
        if (indices[i] < 0 || static_cast<size_t>(indices[i]) >= gallery_ids_.size())
        {
            continue;
        }
        results.push_back({distances[i], gallery_ids_[static_cast<size_t>(indices[i])]});
    }
    return results;
}

bool ImageSearch::Impl::isReady() const noexcept
{
    return index_ != nullptr;
}

const ImageSearchConfig &ImageSearch::Impl::config() const noexcept
{
    return config_;
}

const fs::path &ImageSearch::Impl::indexPath() const noexcept
{
    return index_path_;
}

std::vector<int64_t> ImageSearch::Impl::galleryIds() const
{
    return gallery_ids_;
}

int ImageSearch::Impl::featureDim() const noexcept
{
    return feature_dim_;
}

void ImageSearch::Impl::ensureExtractor()
{
    if (!extractor_)
    {
        extractor_   = std::make_unique<irt::features::ImageFeatureEncoder>(config_, weights_file_);
        feature_dim_ = extractor_->featureDim();
    }
}

} // namespace irt::search
