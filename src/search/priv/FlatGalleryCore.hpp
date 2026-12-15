#pragma once

#include "CudaDeviceScope.hpp"
#include "FaissSearchCommon.hpp"
#include "IndexGeneration.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <inferrt/search/RoiGallery.hpp>
#include <inferrt/util/FileManifest.hpp>

#pragma warning(push)
#pragma warning(disable : 4244)
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#pragma warning(pop)

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace irt::search::priv {

struct FlatGalleryRow
{
    float   score{0.0f};
    int64_t id{0};
};

inline std::vector<FlatGalleryRow> searchFlatRows(const faiss::Index &index, const std::vector<int64_t> &ids,
                                                const float *query, int top_k)
{
    const int                 result_count = static_cast<int>(std::min<faiss::idx_t>(top_k, index.ntotal));
    std::vector<faiss::idx_t> indices(static_cast<size_t>(result_count));
    std::vector<float>        distances(static_cast<size_t>(result_count));
    index.search(1, query, result_count, distances.data(), indices.data());

    std::vector<FlatGalleryRow> results;
    results.reserve(static_cast<size_t>(result_count));
    for (int i = 0; i < result_count; ++i)
    {
        if (indices[i] < 0 || static_cast<size_t>(indices[i]) >= ids.size() || !std::isfinite(distances[i]))
            continue;
        results.push_back({distances[i], ids[static_cast<size_t>(indices[i])]});
    }
    return results;
}

template<class Result>
std::vector<Result> toSearchResults(const std::vector<FlatGalleryRow> &rows)
{
    std::vector<Result> out;
    out.reserve(rows.size());
    for (const auto &row : rows)
        out.push_back({row.score, row.id});
    return out;
}

inline std::vector<int64_t> loadGalleryIdsFromManifest(const irt::util::ManifestMap &manifest,
                                                       const std::string          &prefix)
{
    const auto number = [&]<typename T>(const std::string &key, T &out)
    {
        const auto value  = irt::util::manifestValue(manifest, key);
        const auto end    = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, out);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid gallery manifest field: %s",
                                 key.c_str());
    };
    size_t count = 0;
    number(prefix + "_count", count);
    if (!count || count > manifest.size())
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid gallery manifest count");

    std::vector<int64_t>        ids(count);
    internal::Fnv1a64           digest;
    std::unordered_set<int64_t> seen;
    for (size_t i = 0; i < count; ++i)
    {
        const auto item_prefix = prefix + "." + std::to_string(i);
        number(item_prefix + ".id", ids[i]);
        const auto source = manifest.find(item_prefix + ".source");
        if (source == manifest.end() || source->second.empty())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing gallery source entry");
        addRow(digest, std::to_string(ids[i]), source->second);
        if (!seen.insert(ids[i]).second)
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate ID in gallery manifest");
    }
    if (!util::manifestValueEquals(manifest, prefix + "_rows_fnv1a64", std::to_string(digest.value())))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Gallery row mapping checksum mismatch");
    return ids;
}

struct FlatGallerySnapshot
{
    explicit FlatGallerySnapshot(int dim)
        : flat(dim)
    {
    }

    ~FlatGallerySnapshot()
    {
        model::internal::CudaDeviceScope scope(device, model::internal::CudaDeviceScope::Cleanup{});
        gpu.index.reset();
        gpu.gpu_resources.reset();
    }

    std::vector<FlatGalleryRow> search(const float *row, int k) const
    {
        if (ids.empty())
            return {};
        if (!gpu.index)
            return searchFlatRows(flat, ids, row, k);
        std::lock_guard lock(mutex);
        model::internal::CudaDeviceScope scope(device);
        return searchFlatRows(*gpu.index, ids, row, k);
    }

    faiss::IndexFlatIP     flat;
    std::vector<int64_t>   ids;
    int                    device{-1};
    FaissIndexBundle       gpu;
    mutable std::mutex     mutex;
};

struct FlatGalleryStore
{
    std::shared_ptr<features::ImageFeatureEncoder> encoder;
    FlatIndex                                      index;
    std::string                                    kind;
    std::string                                    prefix;
    std::mutex                                     writer;
    std::atomic<std::shared_ptr<const FlatGallerySnapshot>> active;

    FlatGalleryStore(std::shared_ptr<features::ImageFeatureEncoder> enc, FlatIndex idx, std::string k,
                     std::string p, const char *owner)
        : encoder(std::move(enc))
        , index(idx)
        , kind(std::move(k))
        , prefix(std::move(p))
    {
        if (!encoder)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing image encoder");
        validateIndexOptions({index.backend, IndexStorage::RAM}, owner);
        active.store(std::make_shared<FlatGallerySnapshot>(encoder->featureDim()));
    }

    void publish(std::shared_ptr<FlatGallerySnapshot> next)
    {
        if (index.backend == FaissBackend::GPU)
        {
            next->device = encoder->execution().runtime.deviceId();
            model::internal::CudaDeviceScope scope(next->device);
            next->gpu = cloneCpuIndexToGpu(&next->flat, next->device);
        }
        active.store(std::move(next));
    }

    void commitRows(std::shared_ptr<const FlatGallerySnapshot> current, std::span<const int64_t> ids,
                    std::span<const float> rows)
    {
        const size_t expected = checkedSizeMul(ids.size(), size_t(current->flat.d), "Gallery vector count");
        if (rows.size() != expected || !std::all_of(rows.begin(), rows.end(), [](float x) { return std::isfinite(x); }))
            throw Exception(Status::INVALID_OPERATION, "Invalid encoder output");
        auto next   = std::make_shared<FlatGallerySnapshot>(current->flat.d);
        next->flat  = current->flat;
        next->ids   = current->ids;
        next->ids.insert(next->ids.end(), ids.begin(), ids.end());
        next->flat.add(static_cast<faiss::idx_t>(ids.size()), rows.data());
        publish(std::move(next));
    }

    std::shared_ptr<FlatGallerySnapshot> read(const std::filesystem::path &path) const
    {
        auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(path));
        if (!util::manifestValueEquals(manifest, "kind", kind)
            || !util::manifestValueEquals(manifest, "representation", encoder->representation())
            || !util::manifestValueEquals(manifest, "index_fnv1a64", util::fileChecksum(path)))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Incompatible gallery");
        auto ids = loadGalleryIdsFromManifest(manifest, prefix);
        std::unique_ptr<faiss::Index> raw(faiss::read_index(path.string().c_str()));
        auto                          flat = dynamic_cast<faiss::IndexFlat *>(raw.get());
        const size_t expected_floats = checkedSizeMul(ids.size(), size_t(encoder->featureDim()), "Gallery float count");
        if (!flat || flat->d != encoder->featureDim() || flat->metric_type != faiss::METRIC_INNER_PRODUCT
            || flat->ntotal != static_cast<faiss::idx_t>(ids.size()) || !flat->is_trained
            || flat->codes.size() != checkedSizeMul(expected_floats, sizeof(float), "Gallery vector bytes"))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid gallery vectors");
        const float *xb = flat->get_xb();
        if (!std::all_of(xb, xb + expected_floats, [](float x) { return std::isfinite(x); }))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Non-finite gallery vector payload");
        auto next         = std::make_shared<FlatGallerySnapshot>(flat->d);
        next->ids         = std::move(ids);
        next->flat.codes  = std::move(flat->codes);
        next->flat.ntotal = flat->ntotal;
        return next;
    }

    template<class Result>
    std::vector<Result> searchQuery(const std::string &signature, std::span<const float> values, int top_k) const
    {
        auto snap = active.load();
        if (top_k <= 0 || signature != encoder->representation() || values.size() != size_t(snap->flat.d)
            || !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid top_k or incompatible gallery query");
        return toSearchResults<Result>(snap->search(values.data(), top_k));
    }

    template<class Result>
    std::vector<std::vector<Result>> searchBatchOnSnapshot(
        const std::shared_ptr<const FlatGallerySnapshot> &snap,
        std::span<const cv::Mat> samples, int top_k) const
    {
        if (!snap || top_k <= 0)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected valid gallery snapshot and positive top_k");
        std::vector<std::vector<Result>> results;
        if (samples.empty())
            return results;
        auto rows = encoder->extractBatch(samples);
        if (rows.size() != checkedSizeMul(samples.size(), size_t(snap->flat.d), "Gallery batch")
            || !std::all_of(rows.begin(), rows.end(), [](float x) { return std::isfinite(x); }))
            throw Exception(Status::INVALID_OPERATION, "Invalid query batch");
        results.reserve(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
            results.push_back(toSearchResults<Result>(snap->search(rows.data() + i * snap->flat.d, top_k)));
        return results;
    }

    template<class Result>
    std::vector<std::vector<Result>> searchBatch(std::span<const cv::Mat> samples, int top_k) const
    {
        return searchBatchOnSnapshot<Result>(active.load(), samples, top_k);
    }

    size_t size() const noexcept
    {
        return active.load()->ids.size();
    }

    void save(const std::filesystem::path &path) const
    {
        auto snap = active.load();
        if (snap->ids.empty() || path.empty())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a populated gallery and destination");
        auto        stage = internal::IndexGeneration::stage(path, internal::IndexFormat::Faiss);
        const auto &file  = stage->payload();
        faiss::write_index(&snap->flat, file.string().c_str());
        util::ManifestEntries fields{{"kind", kind},
                                     {"representation", encoder->representation()},
                                     {"index_fnv1a64", util::fileChecksum(file)},
                                     {prefix + "_count", std::to_string(snap->ids.size())}};
        internal::Fnv1a64 digest;
        for (size_t i = 0; i < snap->ids.size(); ++i)
        {
            const auto        item_prefix = prefix + "." + std::to_string(i);
            internal::Fnv1a64 row;
            row.update({reinterpret_cast<const char *>(snap->flat.get_xb() + i * snap->flat.d),
                        size_t(snap->flat.d) * sizeof(float)});
            auto source = std::to_string(row.value());
            fields.emplace_back(item_prefix + ".id", std::to_string(snap->ids[i]));
            addRow(digest, fields.back().second, source);
            fields.emplace_back(item_prefix + ".source", source);
        }
        fields.emplace_back(prefix + "_rows_fnv1a64", std::to_string(digest.value()));
        util::writeJsonManifest(util::manifestPathForDataFile(file), fields);
        stage->seal();
        if (read(file)->ids != snap->ids)
            throw Exception(Status::INVALID_OPERATION, "Staged gallery changed");
        stage->publish();
    }

    void load(const std::filesystem::path &path)
    {
        std::lock_guard lock(writer);
        auto            generation = internal::IndexGeneration::open(path, internal::IndexFormat::Faiss);
        if (!generation)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "No published gallery found");
        publish(read(generation->payload()));
    }
};

} // namespace irt::search::priv
