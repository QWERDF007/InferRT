/**
 * @file DinoEngine.cpp
 * @brief 本地索引建库与区域查询编排。
 */

#include "DinoEngine.hpp"

#include "DinoDescriptors.hpp"
#include "DinoFineMatch.hpp"
#include "DinoFusion.hpp"
#include "DinoGeometry.hpp"
#include "DinoPaths.hpp"
#include "DinoProfile.hpp"
#include "DinoScan.hpp"
#include "DinoSearchCache.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <mutex>
#include <new>
#include <sstream>
#include <utility>
#include <variant>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

namespace fs = std::filesystem;

namespace irt::features::priv {

namespace {

void checkCancellation(const DinoOperationControl &control)
{
    if (control.cancelled && control.cancelled())
        throw Exception(Status::INVALID_OPERATION, "Cancelled");
}

constexpr const char *kDefaultIndexDirectoryName = "dino_region_index";

void reportProgress(const DinoBuildProgressCallback &callback, const DinoBuildStage stage,
                    const size_t batch_index, const size_t batch_begin, const size_t batch_count,
                    const size_t processed, const size_t total, const std::string &message = {})
{
    if (!callback)
    {
        return;
    }
    DinoBuildProgress progress;
    progress.stage           = stage;
    progress.batch_index     = batch_index;
    progress.batch_begin     = batch_begin;
    progress.batch_count     = batch_count;
    progress.processed_count = processed;
    progress.total_count     = total;
    progress.message         = message;
    callback(progress);
}

void reportSearchProgress(const DinoSearchProgressCallback &callback, const DinoSearchStage stage,
                          const size_t batch_index, const size_t batch_begin, const size_t batch_count,
                          const size_t processed, const size_t total, const std::string &message = {})
{
    if (!callback)
    {
        return;
    }
    DinoSearchProgress progress;
    progress.stage           = stage;
    progress.batch_index     = batch_index;
    progress.batch_begin     = batch_begin;
    progress.batch_count     = batch_count;
    progress.processed_count = processed;
    progress.total_count     = total;
    progress.message         = message;
    callback(progress);
}

DinoSearchResponse runSearchPipeline(DinoSearchSnapshot &snapshot, const DinoQuery &query,
                                     const DinoSearchOptions &request, const DinoRegionSearchConfig &config,
                                     DinoBackbone &backbone, const DinoViewPlanner &planner,
                                     const DinoSearchProgressCallback &progress_callback, const DinoDeadline &deadline,
                                     const DinoOperationControl &control)
{
    DinoSearchResponse detail;
    const auto &reader = snapshot.reader;
    const auto &extractor_key = backbone.signature().weights_checksum;

    checkCancellation(control);

    reportSearchProgress(progress_callback, DinoSearchStage::RegionScan, 0, 0, reader.views().size(), reader.views().size(), reader.views().size(), "scan region descriptors");
    const int64_t excluded_image_id = request.exclude == DinoExclusion::Image ? request.query_image_id : -1;
    const int64_t excluded_roi_image = request.exclude == DinoExclusion::Roi ? request.query_image_id : -1;
    auto scan = dinoScan(reader, query, config, deadline, excluded_image_id, request.allowed_image_ids, control);
    detail.timings.region_scan_ms          = scan.region_scan_ms;
    detail.timings.local_scan_ms           = scan.local_scan_ms;
    detail.timings.local_window_rescore_ms = scan.window_rescore_ms;

    checkCancellation(control);

    reportSearchProgress(progress_callback, DinoSearchStage::Fusion, 0, 0, scan.region_candidates.size() + scan.local_candidates.size(), scan.region_candidates.size() + scan.local_candidates.size(), scan.region_candidates.size() + scan.local_candidates.size(), "fuse coarse candidates");
    const auto fusion_started = dinoNowMs();
    const auto fused = dinoFuseCandidates(scan.region_candidates, scan.local_candidates, config);
    detail.timings.fusion_ms = dinoNowMs() - fusion_started;
    detail.total_candidates = fused.candidates.size();
    const std::vector<DinoCandidate> *candidate_groups[] = {
        &scan.region_candidates, &scan.local_candidates, &fused.candidates};
    std::vector<DinoCoarseCandidate> *reported_groups[] = {
        &detail.region_candidates, &detail.local_candidates, &detail.coarse_candidates};
    for (size_t group = 0; group < 3; ++group)
    {
        auto &reported = *reported_groups[group];
        reported.reserve(candidate_groups[group]->size());
        for (const auto &candidate : *candidate_groups[group])
        {
            const auto image_index = reader.imageIndexById(candidate.image_id);
            if (image_index < 0)
                continue;
            const auto &image = reader.images()[static_cast<size_t>(image_index)];
            if (excluded_image_id >= 0 && image.image_id == excluded_image_id)
                continue;
            const auto crop = dinoExpandRect(candidate.source_bbox, config.fine_match.fine_candidate_expand,
                                              image.width, image.height);
            reported.push_back({image.image_id,
                {static_cast<float>(crop.x0), static_cast<float>(crop.y0),
                 static_cast<float>(crop.x1), static_cast<float>(crop.y1)}});
        }
    }

    checkCancellation(control);

    reportSearchProgress(progress_callback, DinoSearchStage::FineMatch, 0, 0, fused.candidates.size(), 0,
                         fused.candidates.size(), "start fine match");
    checkCancellation(control);
    const auto reportFine = [&](const DinoSearchProgress &event)
    {
        if (progress_callback)
            progress_callback(event);
        checkCancellation(control);
    };
    auto fine
        = dinoFineMatch(reader, query, fused.candidates, config, backbone, planner, snapshot.images, snapshot.features,
                        extractor_key, deadline, excluded_roi_image, request.image_resolver, reportFine);
    checkCancellation(control);
    detail.score_kind          = config.fine_match.fine_verify_k > 0 ? "tight_global_and_grid" : "localization";
    detail.verified_candidates = config.fine_match.fine_verify_k > 0 ? fine.results.size() : 0;
    const auto report_boxes = [](const std::vector<DinoMatchResult> &source, std::vector<DinoCoarseCandidate> &target)
    {
        for (const auto &item : source)
            target.push_back({
                item.image_id,
                {static_cast<float>(item.bbox.x0), static_cast<float>(item.bbox.y0), static_cast<float>(item.bbox.x1),
                           static_cast<float>(item.bbox.y1)}
            });
    };
    report_boxes(fine.localized_results, detail.localized_candidates);
    report_boxes(fine.verification_input, detail.verification_candidates);
    detail.timings.fine_extract_ms = fine.extract_ms;
    detail.timings.fine_match_ms   = fine.match_ms;

    auto filtered = std::move(fine.results);
    dinoNmsWithinImages(filtered, config.fine_match.fine_nms_iou);

    // 阈值只作用于最终结果集合，不改变粗选覆盖。
    if (config.decision.enable_decision_threshold)
    {
        filtered.erase(std::remove_if(filtered.begin(), filtered.end(),
                                      [&](const DinoMatchResult &match)
                                      { return match.score < config.decision.decision_threshold; }),
                       filtered.end());
    }

    const size_t top_k = request.top_k > 0U ? request.top_k : config.coarse_scan.final_k;
    if (filtered.size() > top_k)
    {
        filtered.resize(top_k);
    }

    const auto output_started = dinoNowMs();
    for (const auto &match : filtered)
    {
        DinoSearchResult result;
        result.image_id             = match.image_id;
        result.bbox                 = DinoSearchRect{static_cast<float>(match.bbox.x0), static_cast<float>(match.bbox.y0),
                                     static_cast<float>(match.bbox.x1), static_cast<float>(match.bbox.y1)};
        result.score                = match.score;
        result.template_similarity  = match.template_similarity;
        result.query_coverage       = match.query_coverage;
        result.spatial_consistency  = match.spatial_consistency;
        if (match.from_region_channel)
        {
            result.coarse_sources.push_back("region");
        }
        if (match.from_local_channel)
        {
            result.coarse_sources.push_back("local");
        }
        detail.results.push_back(std::move(result));
    }

    detail.timings.output_ms = dinoNowMs() - output_started;
    detail.completed_candidates = fine.completed_candidates;
    detail.diagnostics.scanned_region_descriptors  = scan.scanned_region_descriptors;
    detail.diagnostics.scanned_local_descriptors    = scan.scanned_local_descriptors;
    detail.diagnostics.retained_local_views         = scan.retained_local_views;
    detail.diagnostics.region_candidates            = scan.region_candidates.size();
    detail.diagnostics.local_candidates             = scan.local_candidates.size();
    detail.diagnostics.fused_candidates             = fused.candidates.size();
    detail.diagnostics.view_count                   = reader.views().size();
    detail.diagnostics.model_forwards               = fine.model_forwards;
    detail.diagnostics.cache_hits                   = fine.cache_hits;
    detail.diagnostics.query_local_descriptors = 0;
    for (const auto &view : query.views) detail.diagnostics.query_local_descriptors += view.tokens.size();
    detail.diagnostics.query_valid_cells            = static_cast<size_t>(query.valid_cell_count);
    detail.diagnostics.low_local_evidence           = query.low_local_evidence;
    detail.diagnostics.outside_validated_profile    = query.outside_validated_profile;
    detail.diagnostics.peak_rss_bytes               = dinoPeakRssBytes();
    detail.diagnostics.gpu_allocated_peak_bytes     = scan.device_allocated_bytes;
    detail.diagnostics.gpu_reserved_delta_peak_bytes = scan.device_reserved_delta_bytes;
    detail.diagnostics.similarity_backend           = scan.similarity_backend;
    detail.diagnostics.local_scan_compact           = scan.compact_scan;
    detail.diagnostics.query_local_selection
        = query.selection_note + ";similarity_backend=" + scan.similarity_backend;

    const bool timed_out = deadline.expired();
    if (timed_out || scan.incomplete || fine.incomplete)
    {
        detail.status   = timed_out ? DinoSearchStatus::TimedOut : DinoSearchStatus::Incomplete;
        detail.decision = DinoSearchDecision::Incomplete;
        detail.message = timed_out ? "Query exceeded the wall deadline" : "Some candidates failed";
    }
    else
    {
        detail.status = DinoSearchStatus::Completed;
        if (config.decision.enable_decision_threshold)
        {
            detail.decision
                = filtered.empty() ? DinoSearchDecision::NoMatch : DinoSearchDecision::Matches;
            detail.message = "Configured decision threshold applied.";
        }
        else
        {
            detail.decision = DinoSearchDecision::RankedOnly;
            detail.message  = "No frozen decision threshold is configured; results are ranked only.";
        }
    }
    if (!query.profile_note.empty())
    {
        detail.message += (detail.message.empty() ? "" : " ") + query.profile_note;
    }
    return detail;
}

} // namespace

uint64_t dinoPeakRssBytes()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &counters, sizeof(counters)))
    {
        return static_cast<uint64_t>(counters.PeakWorkingSetSize);
    }
    return 0U;
#else
    std::ifstream status("/proc/self/status");
    std::string   line;
    while (std::getline(status, line))
    {
        if (line.rfind("VmHWM:", 0) == 0)
        {
            std::istringstream stream(line.substr(6));
            uint64_t           kilobytes = 0;
            stream >> kilobytes;
            return kilobytes * 1024U;
        }
    }
    return 0U;
#endif
}

DinoBuildReport dinoBuildItems(const std::vector<DinoImageItem> &items, const DinoRegionSearchConfig &config,
                               const fs::path &index_root, const DinoBuildProgressCallback &progress_callback,
                               const DinoOperationControl &control)
{
    dinoValidateConfig(config);
    if (control.cancelled && control.cancelled())
        throw Exception(Status::INVALID_OPERATION, "Cancelled");
    if (items.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery items list is empty");
    }

    reportProgress(progress_callback, DinoBuildStage::LoadingModel, 0, 0, 0, 0, 0, "loading frozen backbone");
    DinoBackbone backbone(config);
    return dinoBuildItemsWithViewExtractor(
        items, config, index_root, backbone.signature().weights_checksum, backbone.patchSize(), backbone.encoderEdge(),
        std::max<size_t>(1U, backbone.maxBatchSize()),
        [&](const DinoCanonicalImage &canonical, const std::vector<DinoViewPlan> &plans)
        {
            auto       spec  = dinoViewPreprocessSpec(backbone.encoderEdge(), backbone.patchSize());
            spec.backend     = config.runtime.preprocess_backend;
            const auto batch = std::max<size_t>(1U, backbone.maxBatchSize());
            std::vector<DinoFeatureGrid> all_grids;
            all_grids.reserve(plans.size());
            for (size_t begin = 0; begin < plans.size(); begin += batch)
            {
                if (control.cancelled && control.cancelled())
                {
                    throw irt::Exception(irt::Status::INVALID_OPERATION, "Cancelled");
                }
                const size_t                count = std::min(batch, plans.size() - begin);
                std::vector<DinoViewRaster> rasters;
                rasters.reserve(count);
                for (size_t view_idx = 0; view_idx < count; ++view_idx)
                {
                    rasters.push_back(dinoRenderView(canonical.image, plans[begin + view_idx], spec));
                }
                auto grids = backbone.extract(rasters);
                for (auto &grid : grids)
                {
                    all_grids.push_back(std::move(grid));
                }
            }
            return all_grids;
        },
        progress_callback, control);
}

DinoBuildReport dinoBuildItemsWithViewExtractor(const std::vector<DinoImageItem> &items,
                                                const DinoRegionSearchConfig &config, const fs::path &index_root,
                                                const std::string &weights_checksum, const int patch_size,
                                                const int encoder_edge, const size_t max_batch_size,
                                                const DinoImageViewsExtractor &extract_views,
                                                const DinoBuildProgressCallback &progress_callback,
                                                const DinoOperationControl &control)
{
    const auto started = dinoNowMs();
    dinoValidateConfig(config);
    if (control.cancelled && control.cancelled())
        throw Exception(Status::INVALID_OPERATION, "Cancelled");

    DinoBuildReport report;
    if (items.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery items list is empty");
    }

    std::unordered_set<int64_t> seen_ids;
    for (const auto &item : items)
    {
        if (!seen_ids.insert(item.image_id).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Duplicate image_id in build items: %lld",
                                 static_cast<long long>(item.image_id));
        }
    }

    DinoViewPlanner planner(patch_size, encoder_edge, config.gallery_views.view_overlap,
                            config.gallery_views.gallery_tile_edges, config.query_features.query_roi_target_lengths);
    DinoDescriptorBuildConfig descriptor_config;
    descriptor_config.coarse_dimension          = config.descriptors.coarse_dimension;
    descriptor_config.local_representatives     = config.descriptors.local_representatives;
    descriptor_config.window.ratios             = config.descriptors.region_window_ratios;
    descriptor_config.window.stride_ratio       = config.descriptors.region_window_stride_ratio;
    descriptor_config.window.min_valid_fraction = config.descriptors.region_min_valid_fraction;
    descriptor_config.merge_enabled             = config.descriptors.merge_enabled;
    descriptor_config.merge_epsilon             = config.descriptors.merge_epsilon;
    descriptor_config.max_leaf_side_patches     = config.descriptors.max_leaf_side_patches;

    const auto      root     = fs::absolute(index_root).lexically_normal();
    const auto      contract = DinoIndexContract::fromConfig(config, weights_checksum);
    DinoIndexWriter writer(root, contract);
    size_t          processed = 0;
    const size_t    batch     = std::max<size_t>(1U, max_batch_size);
    for (size_t index = 0; index < items.size(); ++index)
    {
        const auto &item = items[index];
        if (control.cancelled && control.cancelled())
        {
            writer.abort();
            throw irt::Exception(irt::Status::INVALID_OPERATION, "Cancelled");
        }
        DinoCanonicalImage             canonical;
        std::vector<DinoViewPlan>      plans;
        std::vector<DinoViewDescriptors> staged_descriptors;
        bool                           staged_ok = false;
        try
        {
            canonical = DinoImageLoader::load(item.image_path, item.image_id);
            plans     = planner.planGalleryViews(canonical.record.width, canonical.record.height);
            staged_descriptors.reserve(plans.size());
            for (size_t begin = 0; begin < plans.size(); begin += batch)
            {
                if (control.cancelled && control.cancelled())
                {
                    writer.abort();
                    throw irt::Exception(irt::Status::INVALID_OPERATION, "Cancelled");
                }
                const size_t              count = std::min(batch, plans.size() - begin);
                std::vector<DinoViewPlan> slice(plans.begin() + begin, plans.begin() + begin + count);
                const auto                grids = extract_views(canonical, slice);
                if (grids.size() != slice.size())
                {
                    throw irt::Exception(irt::Status::ERROR_INTERNAL, "Extracted view count mismatch");
                }
                for (size_t view_idx = 0; view_idx < grids.size(); ++view_idx)
                {
                    staged_descriptors.push_back(dinoBuildViewDescriptors(
                        static_cast<int>(begin + view_idx), grids[view_idx], descriptor_config));
                }
            }
            staged_ok = !canonical.image.empty();
        }
        catch (const irt::Exception &error)
        {
            if (error.code() == irt::Status::INVALID_OPERATION)
            {
                writer.abort();
                throw;
            }
            const bool recoverable_input = (error.code() == irt::Status::ERROR_INVALID_ARGUMENT
                                            || error.code() == irt::Status::ERROR_NOT_IMPLEMENTED);
            if (!recoverable_input || !control.allow_partial_failures)
            {
                writer.abort();
                throw irt::Exception(error.code(), "Failed to index gallery image '%s' (id=%lld): %s",
                                     dinoPathToUtf8(item.image_path).c_str(),
                                     static_cast<long long>(item.image_id), error.what());
            }
            report.failed_files.push_back(dinoPathToUtf8(fs::absolute(item.image_path).lexically_normal()));
            report.messages.push_back(std::string("failed: ") + dinoPathToUtf8(item.image_path.filename()) + " -> "
                                      + error.what());
        }
        catch (...)
        {
            writer.abort();
            throw;
        }
        if (!staged_ok && !control.allow_partial_failures)
        {
            writer.abort();
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Failed to index gallery image '%s' (id=%lld)",
                                 dinoPathToUtf8(item.image_path).c_str(),
                                 static_cast<long long>(item.image_id));
        }
        // Only commit an image into the writer once every view and descriptor succeeds.
        if (staged_ok)
        {
            try
            {
                writer.addImage(canonical.record);
                const auto image_index = writer.imageIdentities().size() - 1U;
                for (size_t view_idx = 0; view_idx < plans.size(); ++view_idx)
                {
                    const auto  view_id     = writer.addView(static_cast<int>(image_index), plans[view_idx]);
                    const auto &descriptors = staged_descriptors[view_idx];
                    for (size_t region = 0; region < descriptors.region_meta.size(); ++region)
                    {
                        writer.addRegion(view_id, descriptors.region_meta[region], descriptors.region_vectors[region]);
                    }
                    for (size_t local = 0; local < descriptors.local_meta.size(); ++local)
                    {
                        writer.addLocal(view_id, descriptors.local_meta[local], descriptors.local_vectors[local]);
                    }
                }
            }
            catch (...)
            {
                writer.abort();
                throw;
            }
        }
        ++processed;
        reportProgress(progress_callback, DinoBuildStage::ExtractingViews, index, index, 1, processed,
                       items.size(), dinoPathToUtf8(item.image_path.filename()));
    }
    reportProgress(progress_callback, DinoBuildStage::WritingIndex, 0, 0, items.size(), items.size(), items.size(), "writing index");

    if (writer.imageIdentities().empty())
    {
        writer.abort();
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "No gallery image could be indexed; all inputs failed");
    }

    if (control.cancelled && control.cancelled())
    {
        writer.abort();
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Cancelled");
    }

    if (!control.allow_partial_failures && !report.failed_files.empty())
    {
        writer.abort();
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Aborting strict gallery build: %zu failed images", report.failed_files.size());
    }

    reportProgress(progress_callback, DinoBuildStage::Quantizing, 0, 0, items.size(), items.size(), items.size(), "finalizing compact arrays");
    const auto finish_report = writer.finish();

    report.image_count             = writer.imageIdentities().size();
    report.failed_image_count      = report.failed_files.size();
    report.ready_with_errors       = !report.failed_files.empty();
    report.view_count              = finish_report.view_count;
    report.region_descriptor_count = finish_report.region_descriptor_count;
    report.local_descriptor_count  = finish_report.local_descriptor_count;
    report.original_patch_count    = finish_report.original_patch_count;
    report.index_bytes             = finish_report.index_bytes;
    report.duration_ms             = dinoNowMs() - started;
    report.messages.insert(report.messages.end(), finish_report.messages.begin(), finish_report.messages.end());

    for (size_t index = 0; index < writer.imageIdentities().size(); ++index)
    {
        const auto &identity = writer.imageIdentities()[index];
        DinoImageRecord record;
        record.image_id                 = identity.image_id;
        record.width                    = identity.width;
        record.height                   = identity.height;
        record.view_count               = static_cast<int>(writer.imageViewCount(index));
        record.region_descriptor_count  = static_cast<int>(writer.imageRegionCount(index));
        record.local_descriptor_count   = static_cast<int>(writer.imageLocalCount(index));
        record.original_patch_count     = writer.imagePatchCount(index);
        report.images.push_back(std::move(record));
    }

    reportProgress(progress_callback, DinoBuildStage::Finalizing, 0, 0, report.image_count, report.image_count,
                   report.image_count, "index complete");
    return report;
}

DinoBuildReport dinoBuildIndex(const fs::path &gallery_root, const DinoRegionSearchConfig &config,
                               const fs::path &index_root, const DinoBuildProgressCallback &progress_callback,
                               const DinoOperationControl &control)
{
    if (!fs::exists(gallery_root))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery root does not exist: %s",
                             gallery_root.string().c_str());
    }

    const auto images = DinoImageLoader::collectGalleryImages(gallery_root);
    reportProgress(progress_callback, DinoBuildStage::ScanningImages, 0, 0, images.size(), 0, images.size(), "collecting gallery images");
    if (images.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery root contains no supported image: %s",
                             gallery_root.string().c_str());
    }

    std::vector<DinoImageItem> items;
    items.reserve(images.size());
    for (size_t i = 0; i < images.size(); ++i)
    {
        items.push_back(DinoImageItem{static_cast<int64_t>(i), images[i]});
    }

    const auto root = fs::absolute(index_root.empty() ? gallery_root / ".." / kDefaultIndexDirectoryName : index_root)
                         .lexically_normal();
    return dinoBuildItems(items, config, root, progress_callback, control);
}

 } // namespace irt::features::priv

 namespace irt::features {

 using namespace priv;

 namespace {
 struct QueryRepresentation
 {
     DinoExtractorSignature  extractor;
     std::string             weights_id;
     int                     coarse_dimension;
     PreprocessBackend       preprocessing;
     DinoQueryFeaturesConfig features;
     DinoDiagnosticsConfig   diagnostics;
     bool                    tight;

     bool operator==(const QueryRepresentation &) const = default;
 };

 } // namespace

 struct DinoRegionSearch::Query::Data
 {
     QueryRepresentation representation;
     DinoQuery           features;
 };

 struct DinoRegionSearch::Impl
 {
     explicit Impl(const DinoRegionSearchConfig &cfg)
         : config(cfg)
         , metadata(dinoDescribeBackbone(cfg))
         , planner(metadata.patch_size, metadata.encoder_edge, cfg.gallery_views.view_overlap,
                   cfg.gallery_views.gallery_tile_edges, cfg.query_features.query_roi_target_lengths)
     {
         config.validate();
     }

     const DinoRegionSearchConfig        config;
     const DinoBackboneMetadata          metadata;
     const DinoViewPlanner               planner;
     std::once_flag                      init;
     std::unique_ptr<DinoBackbone>       model;
     std::mutex                          publication;
     std::shared_ptr<DinoSearchSnapshot> active;

     DinoBackbone &backbone()
     {
         std::call_once(init, [&] { model = std::make_unique<DinoBackbone>(config); });
         return *model;
     }

     QueryRepresentation representation()
     {
         return {backbone().signature(),
                 config.model.weights_id,
                 config.descriptors.coarse_dimension,
                 config.runtime.preprocess_backend,
                 config.query_features,
                 config.diagnostics,
                 config.fine_match.fine_verify_k > 0};
     }

     std::shared_ptr<DinoSearchSnapshot> snapshot()
     {
         std::lock_guard lock(publication);
         if (!active)
             throw Exception(Status::NOT_READY, "Load a DINO index before searching");
         return active;
     }

     std::shared_ptr<DinoSearchSnapshot> open(const fs::path &root)
     {
         auto next = std::make_shared<DinoSearchSnapshot>(root);
         next->reader.validateContract(config, backbone().signature().weights_checksum);
         return next;
     }

     struct FileInput
     {
         const DinoSearchRequest &request;
         const fs::path          *root;
     };

     DinoSearchResponse runFile(const DinoSearchRequest &request, const DinoSearchProgressCallback &progress,
                                const DinoOperationControl &control, const fs::path *root = nullptr)
     {
         DinoSearchOptions options{request.request_id,    request.query_image_id,    request.top_k,
                                   request.exclude,       request.allowed_image_ids, request.deadline_ms,
                                   request.image_resolver};
         return run(FileInput{request, root}, options, progress, control);
     }

     using Input = std::variant<FileInput, std::shared_ptr<const Query::Data>>;

     DinoSearchResponse run(Input input, const DinoSearchOptions &options, const DinoSearchProgressCallback &progress,
                            const DinoOperationControl &caller)
     {
         struct Cancelled {};
         DinoOperationControl control;
         if (caller.cancelled)
             control.cancelled = [&caller]
             {
                 if (caller.cancelled())
                     throw Cancelled{};
                 return false;
             };
         if (options.deadline_ms < 0)
             throw Exception(Status::ERROR_INVALID_ARGUMENT, "Request deadline must be zero or positive");
         if (options.exclude != DinoExclusion::None && options.query_image_id < 0)
             throw Exception(Status::ERROR_INVALID_ARGUMENT, "Exclusion requires query_image_id");
         const auto         started = dinoNowMs();
         const DinoDeadline deadline(options.deadline_ms ? options.deadline_ms : config.runtime.query_deadline_ms);
         const auto        *file      = std::get_if<FileInput>(&input);
         const auto        *root      = file ? file->root : nullptr;
         double             decode_ms = 0, extract_ms = 0;
         size_t             forwards   = 0;
         auto stopped = [](DinoSearchStatus status, const char *message)
         {
             DinoSearchResponse result;
             result.status   = status;
             result.decision = status == DinoSearchStatus::Failed ? DinoSearchDecision::Error : DinoSearchDecision::Incomplete;
             result.message  = message;
             return result;
         };
         auto execute = [&]() -> DinoSearchResponse
         {
             // Pin session state before invoking even the cancellation callback.
             auto gallery = root ? nullptr : snapshot();
             checkCancellation(control);
             if (deadline.expired())
                 return stopped(DinoSearchStatus::TimedOut, "Query deadline expired before opening index");
             if (root)
             {
                 gallery = open(*root);
                 checkCancellation(control);
                 if (deadline.expired())
                     return stopped(DinoSearchStatus::TimedOut, "Query deadline expired while opening index");
             }
             DinoQuery        local;
             const DinoQuery *query = &local;
             if (file)
             {
                 reportSearchProgress(progress, DinoSearchStage::Decode, 0, 0, 1, 1, 1, "decode query image");
                 checkCancellation(control);
                 if (deadline.expired())
                     return stopped(DinoSearchStatus::TimedOut, "Query deadline expired before decoding");
                 const auto decoding = dinoNowMs();
                 const auto image    = DinoImageLoader::load(file->request.query_path);
                 const auto roi      = dinoToInternalRoi(file->request.roi, image.record.width, image.record.height);
                 decode_ms           = dinoNowMs() - decoding;
                 if (deadline.expired())
                     return stopped(DinoSearchStatus::TimedOut, "Query deadline expired while decoding");
                 reportSearchProgress(progress, DinoSearchStage::QueryExtract, 0, 0, 1, 1, 1, "extract query features");
                 checkCancellation(control);
                 if (deadline.expired())
                     return stopped(DinoSearchStatus::TimedOut, "Query deadline expired before extraction");
                 const auto extracting = dinoNowMs();
                 local                 = dinoBuildQuery(image, roi, backbone(), planner, config, forwards);
                 extract_ms            = dinoNowMs() - extracting;
             }
             else
             {
                 const auto &encoded = std::get<std::shared_ptr<const Query::Data>>(input);
                 if (!encoded || encoded->representation != representation())
                     throw Exception(Status::ERROR_INVALID_ARGUMENT, "Incompatible DINO query representation");
                 query = &encoded->features;
             }
             if (deadline.expired())
                 return stopped(DinoSearchStatus::TimedOut, "Query deadline expired before scanning");
             return runSearchPipeline(*gallery, *query, options, config, backbone(), planner, progress, deadline,
                                      control);
         };

         DinoSearchResponse result;
         try
         {
             result = execute();
         }
         catch (const Cancelled &)
         {
             result = stopped(DinoSearchStatus::Cancelled, "Query cancelled");
         }
         catch (const Exception &error)
         {
             if (error.code() != Status::ERROR_OUT_OF_MEMORY)
                 throw;
             result = stopped(DinoSearchStatus::Failed, "GPU resource exhausted while searching");
         }
         catch (const std::bad_alloc &)
         {
             result = stopped(DinoSearchStatus::Failed, "Host memory exhausted while searching");
         }
         result.request_id               = options.request_id;
         result.timings.decode_ms        = decode_ms;
         result.timings.query_extract_ms = extract_ms;
         result.timings.wall_ms          = dinoNowMs() - started;
         result.diagnostics.model_forwards += forwards;
         const auto count = result.results.size();
         reportSearchProgress(progress, DinoSearchStage::Output, 0, 0, count, count, count, result.message);
         return result;
     }
 };

 DinoRegionSearch::DinoRegionSearch(const DinoRegionSearchConfig &config)
     : impl_(std::make_unique<Impl>(config))
 {
 }

 DinoRegionSearch::~DinoRegionSearch() = default;

 void DinoRegionSearch::loadIndex(const fs::path &root)
 {
     auto            next = impl_->open(root);
     std::lock_guard lock(impl_->publication);
     impl_->active.swap(next);
 }

 DinoRegionSearch::Query DinoRegionSearch::encode(const cv::Mat &frame, const DinoSearchRoi &region) const
 {
     if (frame.empty() || frame.dims != 2 || frame.type() != CV_8UC3)
         throw Exception(Status::ERROR_INVALID_ARGUMENT, "DINO encode requires a nonempty CV_8UC3 BGR image");
     const auto         roi = dinoToInternalRoi(region, frame.cols, frame.rows);
     DinoCanonicalImage image;
     image.image          = frame;
     image.record.width   = frame.cols;
     image.record.height  = frame.rows;
     auto data            = std::make_shared<Query::Data>();
     data->representation = impl_->representation();
     size_t forwards      = 0;
     data->features       = dinoBuildQuery(image, roi, impl_->backbone(), impl_->planner, impl_->config, forwards);
     return Query(std::move(data));
 }

 DinoSearchResponse DinoRegionSearch::search(const Query &query, const DinoSearchOptions &options,
                                             const DinoSearchProgressCallback &progress,
                                             const DinoOperationControl       &control) const
 {
     return impl_->run(query.data_, options, progress, control);
 }

 DinoSearchResponse DinoRegionSearch::search(const DinoSearchRequest          &request,
                                             const DinoSearchProgressCallback &progress,
                                             const DinoOperationControl       &control) const
 {
     return impl_->runFile(request, progress, control);
 }

 DinoSearchResponse DinoRegionSearch::search(const fs::path &index_root, const DinoSearchRequest &request,
                                             const DinoRegionSearchConfig     &config,
                                             const DinoSearchProgressCallback &progress,
                                             const DinoOperationControl       &control)
 {
     Impl one_shot(config);
     return one_shot.runFile(request, progress, control, &index_root);
 }

 } // namespace irt::features
