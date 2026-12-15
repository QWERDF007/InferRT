/**
 * @file RoiSearchImpl.cpp
 * @brief ROI 搜索匹配 PIMPL 实现。
 */

#include "RoiSearchImpl.hpp"
#include "FlatGalleryCore.hpp"
#include <inferrt/search/RoiGallery.hpp>
#include <atomic>
#include <cmath>

#include "CudaDeviceScope.hpp"
#include "FaissSearchCommon.hpp"
#include "FeatureBatches.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <inferrt/util/FileManifest.hpp>

#pragma warning(push)
#pragma warning(disable : 4244)
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#pragma warning(pop)

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace irt::search {
namespace {

/**
 * @brief 校验并规范化单个 ROI 条目。
 */
RoiSearchItem normalizeItem(const RoiSearchItem &item)
{
    if (item.polygon.empty())
        internal::validateRoi(item.roi);
    auto normalized       = item;
    normalized.image_path = features::normalizeImageFilePath(item.image_path, "RoiSearch");
    return normalized;
}

/**
 * @brief 校验并规范化 ROI 特征库条目。
 */
std::vector<RoiSearchItem> normalizeItems(const std::vector<RoiSearchItem> &items)
{
    if (items.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ROI item list must not be empty");
    }

    std::vector<RoiSearchItem> normalized;
    normalized.reserve(items.size());
    std::unordered_set<int64_t> ids;
    for (const auto &item : items)
    {
        if (!ids.insert(item.roi_id).second)
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate ROI ID");
        normalized.push_back(normalizeItem(item));
    }
    return normalized;
}

/**
 * @brief 解析 ROI Faiss 索引输出路径；空路径使用当前工作目录下的时间戳文件名。
 */
fs::path resolveRoiIndexPath(const fs::path &index_file)
{
    if (index_file.extension() == ".faiss")
        return index_file;
    return irt::util::resolveOutputFilePath(index_file, {}, ".faiss");
}

// Only a source-backed build request checks every image. A snapshot remains usable for ID queries offline.
irt::util::ManifestEntries roiSources(const std::vector<RoiSearchItem> &items, std::vector<std::string> *checksums = nullptr)
{
    irt::util::ManifestEntries      entries;
    internal::Fnv1a64               digest;
    std::map<fs::path, std::string> images;
    for (size_t i = 0; i < items.size(); ++i)
    {
        const auto &item = items[i];
        auto [it, fresh] = images.try_emplace(item.image_path);
        if (fresh)
            it->second = irt::util::fileChecksum(item.image_path);
        if (checksums) checksums->push_back(it->second);
        auto identity = it->second + (item.polygon.empty() ? "/box" : "/polygon");
        auto point    = [&](float x, float y)
        {
            identity
                += "/" + std::to_string(std::bit_cast<uint32_t>(x)) + "," + std::to_string(std::bit_cast<uint32_t>(y));
        };
        if (item.polygon.empty())
        {
            point(item.roi.x1, item.roi.y1);
            point(item.roi.x2, item.roi.y2);
        }
        else
            for (const auto &p : item.polygon) point(p.x, p.y);
        const auto prefix = "roi." + std::to_string(i);
        entries.emplace_back(prefix + ".id", std::to_string(item.roi_id));
        priv::addRow(digest, entries.back().second, identity);
        entries.emplace_back(prefix + ".source", std::move(identity));
    }
    entries.emplace_back("roi_rows_fnv1a64", std::to_string(digest.value()));
    entries.emplace_back("roi_count", std::to_string(items.size()));
    return entries;
}

util::ManifestEntries roiRepresentation(const RoiSearchConfig &config, const std::string &checksum)
{
    const auto bits = [](float value)
    {
        return std::to_string(std::bit_cast<uint32_t>(value));
    };
    return {
        {                    "version",                                               "2"},
        {                       "kind",                                      "roi_search"},
        {                      "model",                                 config.model_name},
        {                    "feature",                               config.feature_name},
        {            "weights_fnv1a64",                                          checksum},
        {            "model_precision", model::modelPrecisionName(config.model_precision)},
        {"preprocess_contract_version",                        kPreprocessContractVersion},
        {            "preprocess_spec",  preprocessSemanticFingerprint(config.preprocess)},
        {                       "norm",            features::featureNormName(config.norm)},
        {             "roi_patch_size",                 std::to_string(config.patch_size)},
        {       "roi_crop_margin_bits",                          bits(config.crop_margin)},
        {   "roi_background_keep_bits",                      bits(config.background_keep)},
        {    "roi_spatial_weight_bits",                       bits(config.spatial_weight)},
        {       "roi_max_detail_views",           std::to_string(config.max_detail_views)},
        {     "roi_detail_weight_bits",                        bits(config.detail_weight)}
    };
}

util::ManifestEntries roiContract(const RoiSearchConfig &config, const std::string &checksum)
{
    auto entries = roiRepresentation(config, checksum);
    entries.emplace_back("index_storage", priv::indexStorageName(config.index_storage));
    entries.emplace_back("index_kind", config.exact_search ? "flat_ip" : priv::indexKindName(config));
    entries.emplace_back("roi_exact_search", config.exact_search ? "true" : "false");
    if (priv::useCpuDiskIndex(config))
        entries.emplace_back("ivf_data_file", "index.faiss.ivfdata");
    return entries;
}

std::vector<int64_t> loadRoiIdsFromManifest(const util::ManifestMap &manifest)
{
    const auto number = [&]<typename T>(const std::string &key, T &out)
    {
        const auto value  = irt::util::manifestValue(manifest, key);
        const auto end    = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, out);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid ROI manifest field: %s", key.c_str());
    };
    size_t roi_count = 0;
    number("roi_count", roi_count);
    if (!roi_count || roi_count > manifest.size())
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid ROI manifest count");

    std::vector<int64_t>        ids(roi_count);
    internal::Fnv1a64           digest;
    std::unordered_set<int64_t> seen;
    for (size_t i = 0; i < roi_count; ++i)
    {
        const auto prefix = "roi." + std::to_string(i);
        number(prefix + ".id", ids[i]);
        const auto source = manifest.find(prefix + ".source");
        if (source == manifest.end() || source->second.empty())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing ROI source");
        priv::addRow(digest, std::to_string(ids[i]), source->second);
        if (!seen.insert(ids[i]).second)
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate ROI ID in manifest");
    }
    if (!util::manifestValueEquals(manifest, "roi_rows_fnv1a64", std::to_string(digest.value())))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ROI row mapping checksum mismatch");
    return ids;
}

size_t buildWork(const RoiSearchConfig &config, size_t count)
{
    if (config.exact_search)
        return 1;
    return priv::useCpuDiskIndex(config) ? checkedSizeMul(count, 2U, "ROI build progress") : count;
}

// Scatter grouped encoder output into the caller's original ROI order.
void writeIndex(const fs::path &path, const RoiSearchConfig &config, features::RoiFeatureEncoder &encoder,
                const std::vector<RoiSearchItem> &items, std::span<const std::string> checksums,
                const RoiSearchBuildProgressCallback &callback)
{
    const int  dim      = encoder.featureDim();
    const auto progress = [&](size_t batch, size_t begin, size_t count, size_t processed)
    {
        priv::reportBuildProgress(callback, ImageSearchBuildStage::ExtractingFeatures, batch, begin, count, processed,
                                  items.size());
    };
    progress(0, 0, 0, 0);
    if (config.exact_search)
    {
        const auto vectors = encoder.extractAll(items, progress, checksums);
        priv::reportBuildProgress(callback, ImageSearchBuildStage::BuildingIndex, 0, 0, 0, 0, 1);
        faiss::IndexFlatIP flat(dim);
        flat.add(static_cast<faiss::idx_t>(items.size()), vectors.data());
        faiss::write_index(&flat, path.string().c_str());
        return;
    }

    priv::FeatureStore store(priv::featureStorePath(path), items.size(), dim);
    encoder.extractTo(
        items,
        [&](const std::vector<size_t> &rows, const std::vector<float> &values)
        {
            if (values.size() != checkedSizeMul(rows.size(), size_t(dim), "ROI batch size"))
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid ROI feature batch");
            for (size_t first = 0; first < rows.size();)
            {
                size_t last = first + 1;
                while (last < rows.size() && rows[last] == rows[last - 1] + 1) ++last;
                store.writeBatchAt(rows[first], last - first,
                                   std::span(values).subspan(first * dim, (last - first) * dim));
                first = last;
            }
        },
        progress, checksums);
    store.finishWriting();
    priv::reportBuildProgress(callback, ImageSearchBuildStage::BuildingIndex, 0, 0, 0, 0,
                              buildWork(config, items.size()));
    priv::writeConfiguredFaissIndex(
        items.size(), dim, path, priv::faissBuildSettings(config), [&](size_t index) { return store.read(index); },
        [&](size_t begin, size_t count) { return store.readBatch(begin, count); },
        [&](const std::vector<size_t> &indices) { return store.readBatch(indices); }, callback);
}

} // namespace

std::vector<RoiSearchResult> searchRows(const faiss::Index &index, const std::vector<int64_t> &ids,
                                        const float *query, int top_k)
{
    const int                        result_count = static_cast<int>(std::min<faiss::idx_t>(top_k, index.ntotal));
    std::vector<faiss::idx_t>        indices(result_count);
    std::vector<float>               distances(result_count);
    index.search(1, query, result_count, distances.data(), indices.data());

    std::vector<RoiSearchResult> results;
    results.reserve(static_cast<size_t>(result_count));
    for (int i = 0; i < result_count; ++i)
    {
        if (indices[i] < 0 || static_cast<size_t>(indices[i]) >= ids.size() || !std::isfinite(distances[i]))
        {
            continue;
        }
        results.push_back({distances[i], ids[static_cast<size_t>(indices[i])]});
    }
    return results;
}

RoiSearch::Impl::Impl(RoiSearchConfig config)
    : config_(std::move(config))
{
    if (config_.exact_search)
    {
        config_.index_storage = IndexStorage::RAM;
    }
    if (config_.faiss_backend == FaissBackend::GPU)
    {
        config_.index_storage = IndexStorage::RAM;
    }
    if (config_.feature_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "feature name must not be empty");
    }
    features::validateFeatureExtractionConfig(config_, "RoiSearch");
    priv::validateIndexOptions(config_, "RoiSearch");
}

RoiSearch::Impl::~Impl()
{
    model::internal::CudaDeviceScope scope(faiss_gpu_resources_ ? config_.model_runtime.deviceId() : -1,
                                           model::internal::CudaDeviceScope::Cleanup{});
    index_.reset();
    faiss_gpu_resources_.reset();
}

void RoiSearch::Impl::buildOrLoad(const fs::path &weights, const std::vector<RoiSearchItem> &gallery,
                                  const fs::path &index_file, bool rebuild, RoiSearchBuildProgressCallback callback)
{
    const auto index    = resolveRoiIndexPath(index_file);
    const auto items    = normalizeItems(gallery);
    const auto checksum = util::fileChecksum(weights);
    std::vector<std::string> checksums;
    const auto sources = roiSources(items, &checksums);
    auto       expected = roiContract(config_, checksum);
    expected.insert(expected.end(), sources.begin(), sources.end());

    if (!rebuild && fs::exists(index))
    {
        if (auto current = internal::IndexGeneration::open(index, internal::IndexFormat::Faiss))
        {
            const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(current->payload()));
            if (util::manifestMatches(manifest, expected))
            {
                priv::reportBuildProgress(callback, ImageSearchBuildStage::LoadingIndex, 0, 0, 0, 0, 1);
                loadGeneration(weights, index, std::move(current), manifest);
                priv::reportBuildProgress(callback, ImageSearchBuildStage::LoadingIndex, 0, 0, 0, 1, 1);
                return;
            }
        }
    }

    auto stage = internal::IndexGeneration::stage(index, internal::IndexFormat::Faiss);
    priv::reportBuildProgress(callback, ImageSearchBuildStage::LoadingModel, 0, 0, 0, 0, 1);
    auto encoder = priv::loadEncoder<features::RoiFeatureEncoder>(config_, weights, checksum);
    priv::reportBuildProgress(callback, ImageSearchBuildStage::LoadingModel, 0, 0, 0, 1, 1);
    const auto &payload = stage->payload();
    writeIndex(payload, config_, *encoder, items, checksums, callback);
    if (sources != roiSources(items) || checksum != util::fileChecksum(weights))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ROI inputs changed during extraction");

    expected.emplace_back("feature_dim", std::to_string(encoder->featureDim()));
    auto files = priv::payloadIdentity(payload, config_);
    expected.insert(expected.end(), files.begin(), files.end());
    const auto sidecar = util::manifestPathForDataFile(payload);
    util::writeJsonManifest(sidecar, expected);
    const auto total = buildWork(config_, items.size());
    priv::reportBuildProgress(callback, ImageSearchBuildStage::BuildingIndex, 0, 0, 0, total, total);
    stage->seal();
    const auto manifest = util::loadJsonManifest(sidecar);
    if (manifest.size() != expected.size() || !util::manifestMatches(manifest, expected))
        throw Exception(Status::INVALID_OPERATION, "ROI staged manifest changed");
    loadGeneration(weights, index, stage, manifest);
    extractor_ = std::move(encoder);
    stage->publish();
}

void RoiSearch::Impl::load(const fs::path &weights, const fs::path &index)
{
    if (index.empty() || !fs::exists(index))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ROI index path is missing");
    auto current = internal::IndexGeneration::open(index, internal::IndexFormat::Faiss);
    if (!current)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ROI index has no published version");
    const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(current->payload()));
    loadGeneration(weights, index, std::move(current), manifest);
}

void RoiSearch::Impl::loadGeneration(const fs::path &weights, const fs::path &index,
                                     std::shared_ptr<internal::IndexGeneration> generation,
                                     const util::ManifestMap                    &manifest)
{
    const auto &path = generation->payload();
    checksum_        = util::manifestValue(manifest, "weights_fnv1a64");
    uint64_t   hash{};
    const auto end    = checksum_.data() + checksum_.size();
    const auto parsed = std::from_chars(checksum_.data(), end, hash);
    if (parsed.ec != std::errc{} || parsed.ptr != end
        || !util::manifestMatches(manifest, roiContract(config_, checksum_)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT,
                        "ROI manifest mismatch or legacy format; rebuild at a new path");
    if (!util::manifestMatches(manifest, priv::payloadIdentity(path, config_)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ROI index payload checksum mismatch");

    auto ids               = loadRoiIdsFromManifest(manifest);
    auto settings          = priv::faissBuildSettings(config_);
    settings.faiss_backend = FaissBackend::CPU;
    auto        cpu        = priv::loadConfiguredFaissIndex(path, settings);
    const auto &raw        = *cpu.index;
    if (raw.ntotal != static_cast<faiss::idx_t>(ids.size()) || !raw.is_trained || raw.d <= 0
        || raw.metric_type != faiss::METRIC_INNER_PRODUCT
        || !util::manifestValueEquals(manifest, "feature_dim", std::to_string(raw.d))
        || (config_.exact_search && !dynamic_cast<const faiss::IndexFlat *>(&raw)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "ROI index does not match descriptor or ID mapping");

    feature_dim_    = raw.d;
    representation_ = std::make_shared<Representation>(roiRepresentation(config_, checksum_), feature_dim_);
    weights_file_   = weights.empty() ? fs::path{} : fs::absolute(weights);
    index_path_     = index;
    gallery_ids_    = std::move(ids);
    generation_     = std::move(generation);
    if (config_.faiss_backend == FaissBackend::GPU)
    {
        model::internal::CudaDeviceScope scope(config_.model_runtime.deviceId());
        auto gpu = priv::cloneCpuIndexToGpu(cpu.index.get(), config_.model_runtime.deviceId(), config_.model_precision);
        faiss_gpu_resources_ = std::move(gpu.gpu_resources);
        index_               = std::move(gpu.index);
        if (config_.exact_search)
            host_flat_index_.reset(static_cast<faiss::IndexFlat *>(cpu.index.release()));
    }
    else
        index_ = std::move(cpu.index);
}

std::vector<float> RoiSearch::Impl::encode(const RoiSearchItem &query)
{
    if (!index_)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "RoiSearch index is not ready");
    }
    if (index_->ntotal <= 0)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "RoiSearch index is empty");
    }

    const auto       query_item = normalizeItem(query);
    std::scoped_lock lock(encoder_mutex_);
    ensureExtractor();
    auto query_feature = extractor_->extract(query_item);
    if (query_feature.size() != static_cast<size_t>(index_->d))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ROI query feature dimension mismatch");
    }

    return query_feature;
}

features::RoiFeatureWorkStats RoiSearch::Impl::featureWorkStats() const noexcept
{
    std::scoped_lock lock(encoder_mutex_);
    if (extractor_)
    {
        return extractor_->workStats();
    }
    return {}; // a disk-loaded library has performed no image inference
}

const faiss::IndexFlat *RoiSearch::Impl::getHostFlatIndex() const noexcept
{
    if (!config_.exact_search)
        return nullptr;
    if (host_flat_index_)
    {
        return host_flat_index_.get();
    }
    return dynamic_cast<const faiss::IndexFlat *>(index_.get());
}

RoiSearch::ExactFeatures RoiSearch::Impl::copyExactFeatures() const
{
    const auto *flat = getHostFlatIndex();
    if (!flat)
        throw Exception(Status::INVALID_OPERATION, "copyExactFeatures requires an exact ROI index");
    const auto count = checkedSizeMul(gallery_ids_.size(), size_t(feature_dim_), "ROI feature copy");
    return {
        gallery_ids_,
        feature_dim_,
        {flat->get_xb(), flat->get_xb() + count}
    };
}

std::vector<float> RoiSearch::Impl::encodeByRoiId(int64_t roi_id) const
{
    const auto *flat = getHostFlatIndex();
    if (!flat)
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "searchByRoiId requires an exact ROI index");
    }
    const auto it = std::find(gallery_ids_.begin(), gallery_ids_.end(), roi_id);
    if (it == gallery_ids_.end())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ROI ID is not in this feature library");
    }
    const size_t row = static_cast<size_t>(it - gallery_ids_.begin());
    const float *vec = flat->get_xb() + row * flat->d;
    return {vec, vec + flat->d};
}

std::vector<RoiSearchResult> RoiSearch::Impl::searchVector(const float *query, int top_k) const
{
    if (top_k <= 0)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");
    std::unique_lock lock(gpu_search_mutex_, std::defer_lock);
    if (faiss_gpu_resources_)
        lock.lock();
    model::internal::CudaDeviceScope scope(faiss_gpu_resources_ ? config_.model_runtime.deviceId() : -1);
    return searchRows(*index_, gallery_ids_, query, top_k);
}

bool RoiSearch::Impl::isReady() const noexcept
{
    return index_ != nullptr;
}

const RoiSearchConfig &RoiSearch::Impl::config() const noexcept
{
    return config_;
}

const fs::path &RoiSearch::Impl::indexPath() const noexcept
{
    return index_path_;
}

std::vector<int64_t> RoiSearch::Impl::galleryIds() const
{
    return gallery_ids_;
}

int RoiSearch::Impl::featureDim() const noexcept
{
    return feature_dim_;
}

void RoiSearch::Impl::ensureExtractor()
{
    if (!extractor_)
    {
        auto extractor = priv::loadEncoder<features::RoiFeatureEncoder>(config_, weights_file_, checksum_);
        const auto descriptor_dim = extractor->featureDim();
        if (index_ && index_->d != static_cast<faiss::idx_t>(descriptor_dim))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "ROI index feature dimension (%lld) does not match descriptor dimension (%d); "
                                 "rebuild the ROI index",
                                 static_cast<long long>(index_->d), descriptor_dim);
        }
        extractor_ = std::move(extractor);
    }
}


struct RoiGallery::Impl : priv::FlatGalleryStore
{
    Impl(std::shared_ptr<features::ImageFeatureEncoder> enc, FlatIndex idx)
        : FlatGalleryStore(std::move(enc), idx, "image_crops_v1", "roi", "RoiGallery")
    {
    }
};

RoiGallery::RoiGallery(std::shared_ptr<features::ImageFeatureEncoder> encoder, FlatIndex index)
    : impl_(std::make_unique<Impl>(std::move(encoder), index))
{
}

RoiGallery::~RoiGallery() = default;

void RoiGallery::add(const cv::Mat &image, std::span<const cv::Rect> boxes, std::span<const int64_t> ids)
{
    if (boxes.empty() || boxes.size() != ids.size() || image.type() != CV_8UC3 || image.dims != 2)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected BGR image and one ID per rectangle");
    std::lock_guard             lock(impl_->writer);
    auto                        current = impl_->active.load();
    std::unordered_set<int64_t> seen(current->ids.begin(), current->ids.end());
    std::vector<cv::Mat>        crops;
    for (size_t i = 0; i < boxes.size(); ++i)
    {
        const auto &r = boxes[i];
        if (!seen.insert(ids[i]).second || r.empty() || r.x < 0 || r.y < 0
            || r.x > image.cols - r.width || r.y > image.rows - r.height)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Duplicate ROI ID or invalid crop");
        crops.push_back(image(r));
    }
    auto rows = impl_->encoder->extractBatch(crops);
    impl_->commitRows(std::move(current), ids, rows);
}

RoiGallery::Query RoiGallery::encode(const cv::Mat &sample) const
{
    Query q;
    q.signature_ = impl_->encoder->representation();
    q.values_    = impl_->encoder->extract(sample);
    return q;
}

std::vector<RoiSearchResult> RoiGallery::search(const cv::Mat &sample, int top_k) const
{
    return search(encode(sample), top_k);
}

std::vector<RoiSearchResult> RoiGallery::search(const Query &query, int top_k) const
{
    return impl_->searchQuery<RoiSearchResult>(query.signature_, query.values_, top_k);
}

size_t RoiGallery::size() const noexcept
{
    return impl_->size();
}

FaissBackend RoiGallery::backend() const noexcept
{
    return impl_->index.backend;
}

const features::ImageFeatureEncoder &RoiGallery::encoder() const noexcept
{
    return *impl_->encoder;
}

RoiGallery::Snapshot RoiGallery::snapshot() const noexcept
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

std::vector<std::vector<RoiSearchResult>> RoiGallery::searchBatch(std::span<const cv::Mat> samples, int top_k) const
{
    return impl_->searchBatch<RoiSearchResult>(samples, top_k);
}

std::vector<std::vector<RoiSearchResult>> RoiGallery::searchBatch(const Snapshot &snapshot,
                                                                  std::span<const cv::Mat> samples, int top_k) const
{
    if (!impl_ || snapshot.owner_ != impl_.get() || !snapshot.data_)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a valid snapshot belonging to this gallery");
    auto typed = std::static_pointer_cast<const priv::FlatGallerySnapshot>(snapshot.data_);
    return impl_->searchBatchOnSnapshot<RoiSearchResult>(typed, samples, top_k);
}

void RoiGallery::save(const fs::path &path) const
{
    impl_->save(path);
}

void RoiGallery::load(const fs::path &path)
{
    impl_->load(path);
}

} // namespace irt::search
