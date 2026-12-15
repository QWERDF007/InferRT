/**
 * @file ImageSearchImpl.cpp
 * @brief 图像检索 PIMPL：模型加载、特征抽取、Faiss 特征库构建/加载与 Top-K 搜索。
 */

#include "ImageSearchImpl.hpp"

#include "CudaDeviceScope.hpp"
#include "FaissSearchCommon.hpp"
#include "FeatureBatches.hpp"
#include "FeatureImage.hpp"
#include "ImageSearchFaissIndex.hpp"

#include <inferrt/features/ImageFeatureEncoder.hpp>

#include <cmath>
#include <mutex>
#include <span>

#pragma warning(push)
#pragma warning(disable : 4244)
#include <faiss/Index.h>
#pragma warning(pop)

#include <inferrt/core/Exception.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <unordered_set>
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
    if (index_file.extension() == ".faiss")
        return index_file;
    return irt::util::resolveOutputFilePath(index_file, gallery_dir, ".faiss");
}

fs::path resolveExplicitIndexPath(const fs::path &index_file)
{
    if (index_file.extension() == ".faiss")
        return index_file;
    return irt::util::resolveOutputFilePath(index_file, {}, ".faiss");
}

void checkUnique(std::unordered_set<int64_t> &ids, int64_t id)
{
    if (!ids.insert(id).second)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Duplicate ImageSearch image ID: %lld",
                        static_cast<long long>(id));
}

std::vector<ImageSearchItem> normalizeImageItems(const std::vector<ImageSearchItem> &gallery_items)
{
    if (gallery_items.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Image item list must not be empty");
    }

    std::vector<ImageSearchItem> normalized;
    std::unordered_set<int64_t>  ids;
    normalized.reserve(gallery_items.size());
    for (const auto &item : gallery_items)
    {
        checkUnique(ids, item.image_id);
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

irt::util::ManifestEntries galleryIdentity(const std::vector<ImageSearchItem> &items, std::vector<std::string> *checksums = nullptr)
{
    irt::util::ManifestEntries entries{
        {"image_count", std::to_string(items.size())}
    };
    internal::Fnv1a64 digest;
    for (size_t i = 0; i < items.size(); ++i)
    {
        const auto &item   = items[i];
        const auto  prefix = "image." + std::to_string(i);
        entries.emplace_back(prefix + ".id", std::to_string(item.image_id));
        entries.emplace_back(prefix + ".fnv1a64", util::fileChecksum(item.image_path));
        if (checksums) checksums->push_back(entries.back().second);
        priv::addRow(digest, std::to_string(item.image_id), entries.back().second);
    }
    entries.emplace_back("image_rows_fnv1a64", std::to_string(digest.value()));
    return entries;
}

irt::util::ManifestEntries featureContract(const ImageSearchConfig &config, const std::string &checksum)
{
    return {
        {                       "kind",                                    "image_search"},
        {                      "model",                                 config.model_name},
        {                    "feature",                               config.feature_name},
        {            "weights_fnv1a64",                                          checksum},
        {            "model_precision", model::modelPrecisionName(config.model_precision)},
        {                       "norm",            features::featureNormName(config.norm)},
        {            "preprocess_spec",  preprocessSemanticFingerprint(config.preprocess)},
        {"preprocess_contract_version",                        kPreprocessContractVersion},
    };
}

util::ManifestEntries searchContract(const ImageSearchConfig &config, const std::string &checksum)
{
    auto entries = featureContract(config, checksum);
    entries.emplace_back("index_storage", priv::indexStorageName(config.index_storage));
    entries.emplace_back("index_kind", priv::indexKindName(config));
    return entries;
}

void requireFields(const irt::util::ManifestMap &manifest, const irt::util::ManifestEntries &fields)
{
    for (const auto &[key, value] : fields)
        if (!irt::util::manifestValueEquals(manifest, key, value))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch index mismatch: %s; use --rebuild-index",
                            key.c_str());
}

util::ManifestMap saveImageSearchManifest(const fs::path &index_path, irt::util::ManifestEntries entries,
                                          const ImageSearchConfig &config, const fs::path &gallery_dir)
{
    auto payload = priv::payloadIdentity(index_path, config);
    entries.insert(entries.end(), payload.begin(), payload.end());
    entries.emplace_back("gallery_dir",
                         gallery_dir.empty() ? "<explicit_path_list>" : fs::absolute(gallery_dir).generic_string());
    entries.emplace_back("model_runtime", config.model_runtime.toString());
    entries.emplace_back("preprocess_backend", features::preprocessBackendName(config.preprocess_backend));
    entries.emplace_back("model_batch_size", std::to_string(config.model_batch_size));
    entries.emplace_back("faiss_backend", priv::faissBackendName(config.faiss_backend));
    if (priv::useCpuDiskIndex(config))
        entries.emplace_back("ivf_data_file", priv::cpuOnDiskIvfDataPath(index_path).filename().generic_string());
    const auto path = util::manifestPathForDataFile(index_path);
    util::writeJsonManifest(path, entries);
    auto saved = util::loadJsonManifest(path);
    requireFields(saved, entries);
    return saved;
}

std::vector<int64_t> loadImageIdsFromManifest(const util::ManifestMap &manifest, const faiss::Index &index)
{
    if (index.metric_type != faiss::METRIC_INNER_PRODUCT || !index.is_trained || index.d <= 0 || index.ntotal <= 0
        || static_cast<uint64_t>(index.ntotal) > manifest.size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid ImageSearch index geometry or metric");
    requireFields(manifest, {
                                {"image_count", std::to_string(index.ntotal)},
                                {"feature_dim",      std::to_string(index.d)}
    });
    const auto           count = static_cast<size_t>(index.ntotal);
    std::vector<int64_t> ids;
    ids.reserve(count);
    internal::Fnv1a64 digest;
    std::unordered_set<int64_t> seen;
    for (size_t i = 0; i < count; ++i)
    {
        const auto key   = "image." + std::to_string(i) + ".id";
        const auto value = util::manifestValue(manifest, key);
        int64_t    id;
        const auto end    = value.data() + value.size();
        auto [ptr, error] = std::from_chars(value.data(), end, id);
        if (error != std::errc{} || ptr != end)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid ImageSearch manifest field %s", key.c_str());
        checkUnique(seen, id);
        const auto source = util::manifestValue(manifest, "image." + std::to_string(i) + ".fnv1a64");
        if (source.empty() || source.find_first_not_of("0123456789") != std::string::npos)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid ImageSearch row source");
        priv::addRow(digest, std::to_string(id), source);
        ids.push_back(id);
    }
    requireFields(manifest, {{"image_rows_fnv1a64", std::to_string(digest.value())}});
    return ids;
}

void reportStage(const ImageSearchBuildProgressCallback &callback, ImageSearchBuildStage stage, size_t processed,
                 size_t total)
{
    priv::reportBuildProgress(callback, stage, 0, 0, 0, processed, total);
}

void extractFeaturesToStore(const std::vector<fs::path> &image_paths, const std::vector<std::string> &checksums,
                             irt::features::ImageFeatureEncoder &extractor,
                            priv::FeatureStore &store, const ImageSearchBuildProgressCallback &progress_callback)
{
    const size_t image_count = image_paths.size();
    reportStage(progress_callback, ImageSearchBuildStage::ExtractingFeatures, 0, image_count);

    internal::processFeatureBatches(
        image_count, extractor.maxBatchSize(), extractor.featureDim(),
        [&](size_t begin, size_t count)
        {
            std::vector<cv::Mat> images;
            images.reserve(count);
            for (size_t i = begin; i < begin + count; ++i)
                images.push_back(internal::loadImageForPreprocess(image_paths[i], extractor.preprocessSpec(), checksums[i]));
            return extractor.extractBatch(images);
        },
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

void buildIndexFromStore(const std::vector<ImageSearchItem> &gallery_items, const fs::path &index_path,
                         const priv::FaissBuildSettings &config, priv::FeatureStore &store,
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

    priv::writeConfiguredFaissIndex(item_count, store.featureDim(), index_path, config, load_feature,
                                    load_feature_batch, load_feature_index_batch, progress_callback);
}

} // namespace

struct ImageSearch::Query::Data
{
    util::ManifestEntries representation;
    std::vector<float>    values;
};

struct ImageSearch::Impl::Snapshot
{
    Snapshot(const ImageSearchConfig &config, const fs::path &weights, const std::string &checksum,
             const fs::path &index, priv::FaissIndexBundle bundle, std::vector<int64_t> ids,
             std::unique_ptr<features::ImageFeatureEncoder> encoder = {})
        : weights(fs::absolute(weights))
        , checksum(checksum)
        , path(index)
        , representation(featureContract(config, checksum))
        , ids(std::move(ids))
        , bundle(std::move(bundle))
        , encoder(std::move(encoder))
        , device(this->bundle.gpu_resources ? config.model_runtime.deviceId() : -1)
    {
    }

    ~Snapshot()
    {
        model::internal::CudaDeviceScope scope(device, model::internal::CudaDeviceScope::Cleanup{});
        bundle.index.reset();
        bundle.gpu_resources.reset();
    }

    features::ImageFeatureEncoder &getEncoder(const ImageSearchConfig &config)
    {
        std::call_once(
            init,
            [&]
            {
                if (encoder)
                    return;
                auto candidate = priv::loadEncoder<features::ImageFeatureEncoder>(config, weights, checksum);
                if (candidate->featureDim() != bundle.index->d)
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch encoder does not match index");
                encoder = std::move(candidate);
            });
        return *encoder;
    }

    Query encode(const ImageSearchConfig &config, const auto &image)
    {
        Query query;
        query.data_ = std::make_shared<Query::Data>(representation, getEncoder(config).extract(image));
        return query;
    }

    std::vector<ImageSearchResult> search(std::span<const float> values, int k) const
    {
        if (values.size() != static_cast<size_t>(bundle.index->d))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch query dimension mismatch");
        const auto                count = std::min(size_t(k), ids.size());
        std::vector<faiss::idx_t> indices(count);
        std::vector<float>        distances(count);
        {
            std::unique_lock lock(gpu_mutex, std::defer_lock);
            if (bundle.gpu_resources)
                lock.lock();
            model::internal::CudaDeviceScope scope(device);
            bundle.index->search(1, values.data(), count, distances.data(), indices.data());
        }
        std::vector<ImageSearchResult> results;
        results.reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            if (indices[i] == -1)
                continue;
            if (indices[i] < 0 || size_t(indices[i]) >= ids.size() || !std::isfinite(distances[i]))
                throw Exception(Status::INVALID_OPERATION, "Invalid ImageSearch result");
            results.push_back({distances[i], ids[size_t(indices[i])]});
        }
        return results;
    }

    std::shared_ptr<internal::IndexGeneration>    generation;
    fs::path                                       weights;
    std::string                                    checksum;
    fs::path                                       path;
    util::ManifestEntries                          representation;
    std::vector<int64_t>                           ids;
    priv::FaissIndexBundle                         bundle;
    std::once_flag                                 init;
    std::unique_ptr<features::ImageFeatureEncoder> encoder;
    int                                            device;
    mutable std::mutex                             gpu_mutex;
};

ImageSearch::Impl::Impl(ImageSearchConfig config)
    : config_(std::move(config))
{
    if (config_.faiss_backend == FaissBackend::GPU)
    {
        config_.index_storage = IndexStorage::RAM;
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
    auto generation = internal::IndexGeneration::open(index_file, internal::IndexFormat::Faiss);
    if (!generation)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch has no published generation");
    const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(generation->payload()));
    if (manifest.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing ImageSearch manifest; use --rebuild-index");
    requireFields(manifest, searchContract(config_, util::fileChecksum(weights_file)));
    active_.store(loadIndex(weights_file, index_file, manifest, std::move(generation)));
}

std::shared_ptr<ImageSearch::Impl::Snapshot> ImageSearch::Impl::loadIndex(
    const fs::path &weights_file, const fs::path &index_file, const irt::util::ManifestMap &manifest,
    std::shared_ptr<internal::IndexGeneration> generation)
{
    const auto &payload = generation->payload();
    requireFields(manifest, priv::payloadIdentity(payload, config_));
    model::internal::CudaDeviceScope device(
        config_.faiss_backend == FaissBackend::GPU ? config_.model_runtime.deviceId() : -1);
    auto loaded = priv::loadConfiguredFaissIndex(payload, priv::faissBuildSettings(config_));

    auto ids    = loadImageIdsFromManifest(manifest, *loaded.index);
    auto result = std::make_shared<Snapshot>(config_, weights_file, util::manifestValue(manifest, "weights_fnv1a64"),
                                             index_file, std::move(loaded), std::move(ids));
    result->generation = std::move(generation);
    return result;
}

void ImageSearch::Impl::buildOrLoadItems(const fs::path &weights_file, const fs::path &gallery_dir,
                                         std::vector<ImageSearchItem> gallery_items, const fs::path &index_path,
                                         bool rebuild_index, ImageSearchBuildProgressCallback progress_callback)
{
    const auto checksum = util::fileChecksum(weights_file);
    auto       expected = searchContract(config_, checksum);
    std::vector<std::string> checksums;
    const auto gallery = galleryIdentity(gallery_items, &checksums);
    expected.insert(expected.end(), gallery.begin(), gallery.end());
    if (!rebuild_index && indexExists(index_path))
    {
        auto generation = internal::IndexGeneration::open(index_path, internal::IndexFormat::Faiss);
        if (generation)
        {
            const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(generation->payload()));
            if (util::manifestMatches(manifest, expected))
            {
                reportStage(progress_callback, ImageSearchBuildStage::LoadingIndex, 0, 1);
                auto next = loadIndex(weights_file, index_path, manifest, std::move(generation));
                reportStage(progress_callback, ImageSearchBuildStage::LoadingIndex, 1, 1);
                active_.store(std::move(next));
                return;
            }
        }
    }
    auto stage = internal::IndexGeneration::stage(index_path, internal::IndexFormat::Faiss);
    reportStage(progress_callback, ImageSearchBuildStage::LoadingModel, 0, 1);
    auto extractor = priv::loadEncoder<features::ImageFeatureEncoder>(config_, weights_file, checksum);
    reportStage(progress_callback, ImageSearchBuildStage::LoadingModel, 1, 1);

    const auto &staged        = stage->payload();
    const auto  gallery_paths = imageItemPaths(gallery_items);
    auto        gallery_ids   = imageItemIds(gallery_items);
    {
        priv::FeatureStore feature_store(priv::featureStorePath(staged), gallery_items.size(), extractor->featureDim());
        extractFeaturesToStore(gallery_paths, checksums, *extractor, feature_store, progress_callback);

        if (gallery != galleryIdentity(gallery_items) || checksum != util::fileChecksum(weights_file))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch inputs changed during extraction");

        buildIndexFromStore(gallery_items, staged, priv::faissBuildSettings(config_), feature_store, progress_callback);
    }
    expected.emplace_back("feature_dim", std::to_string(extractor->featureDim()));
    const auto   saved      = saveImageSearchManifest(staged, std::move(expected), config_, gallery_dir);
    const size_t total_work = priv::useCpuDiskIndex(config_)
                                ? irt::checkedSizeMul(gallery_ids.size(), 2U, "ImageSearch build progress")
                                : gallery_ids.size();
    reportStage(progress_callback, ImageSearchBuildStage::BuildingIndex, total_work, total_work);
    stage->seal();
    const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(staged));
    if (manifest != saved)
        throw Exception(Status::INVALID_OPERATION, "ImageSearch staged manifest changed");
    auto next = loadIndex(weights_file, index_path, manifest, stage);
    if (next->ids != gallery_ids)
        throw Exception(Status::INVALID_OPERATION, "Staged ImageSearch ID mapping changed");
    next->encoder = std::move(extractor);
    stage->publish();
    active_.store(std::move(next));
}

std::shared_ptr<ImageSearch::Impl::Snapshot> ImageSearch::Impl::snapshot() const
{
    auto current = active_.load();
    if (!current)
        throw Exception(Status::INVALID_OPERATION, "ImageSearch index is not ready");
    return current;
}

ImageSearch::Query ImageSearch::Impl::encode(const cv::Mat &image) const
{
    return snapshot()->encode(config_, image);
}

ImageSearch::Query ImageSearch::Impl::encode(const fs::path &image) const
{
    return snapshot()->encode(config_, image);
}

static void validateTopK(int k)
{
    if (k <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");
}

std::vector<ImageSearchResult> ImageSearch::Impl::search(const Query &query, int k) const
{
    validateTopK(k);
    auto current = snapshot();
    if (!query.data_ || query.data_->representation != current->representation)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ImageSearch query representation mismatch");
    return current->search(query.data_->values, k);
}

std::vector<ImageSearchResult> ImageSearch::Impl::search(const fs::path &image, int k) const
{
    validateTopK(k);
    auto current = snapshot();
    return current->search(current->getEncoder(config_).extract(image), k);
}

std::vector<ImageSearchResult> ImageSearch::Impl::search(const cv::Mat &image, int k) const
{
    validateTopK(k);
    auto current = snapshot();
    return current->search(current->getEncoder(config_).extract(image), k);
}

bool ImageSearch::Impl::isReady() const noexcept
{
    return active_.load() != nullptr;
}

const ImageSearchConfig &ImageSearch::Impl::config() const noexcept
{
    return config_;
}

fs::path ImageSearch::Impl::indexPath() const
{
    auto current = active_.load();
    return current ? current->path : fs::path{};
}

std::vector<int64_t> ImageSearch::Impl::galleryIds() const
{
    auto current = active_.load();
    return current ? current->ids : std::vector<int64_t>{};
}

int ImageSearch::Impl::featureDim() const noexcept
{
    auto current = active_.load();
    return current ? current->bundle.index->d : 0;
}

} // namespace irt::search
