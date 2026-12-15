/**
 * @file DinoContracts.cpp
 * @brief JSON contracts for profile, request, response, and reports.
 */

#include "DinoContracts.hpp"
#include "DinoPaths.hpp"

#include "JsonFields.hpp"
#include <rapidjson/writer.h>
#include <inferrt/core/Exception.hpp>

#include <cmath>
#include <utility>

namespace irt::features::priv {

const char *dinoStatusName(const DinoSearchStatus status) noexcept
{
    switch (status)
    {
    case DinoSearchStatus::Completed:  return "completed";
    case DinoSearchStatus::Incomplete: return "incomplete";
    case DinoSearchStatus::TimedOut:   return "timed_out";
    case DinoSearchStatus::Cancelled:  return "cancelled";
    case DinoSearchStatus::Failed:     return "error";
    default:                           return "unknown";
    }
}

const char *dinoDecisionName(const DinoSearchDecision decision) noexcept
{
    switch (decision)
    {
    case DinoSearchDecision::RankedOnly: return "ranked_only";
    case DinoSearchDecision::Matches:    return "matches";
    case DinoSearchDecision::NoMatch:    return "no_match";
    case DinoSearchDecision::Incomplete: return "incomplete";
    case DinoSearchDecision::Error:      return "error";
    default:                             return "unknown";
    }
}

} // namespace irt::features::priv

namespace irt::features {

namespace {
namespace json = irt::internal::json;

DinoSearchRequest parseRequest(const json::Value &node, std::string default_id)
{
    DinoSearchRequest request;
    request.request_id = std::move(default_id);
    json::read(node, "request_id", request.request_id);
    request.query_path = priv::dinoPathFromUtf8(json::get<std::string>(node, "query_path"));
    if (request.query_path.empty()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a query_path");
    const auto *box = json::find(node, "bbox");
    const auto *polygon = json::find(node, "polygon");
    if ((box != nullptr) == (polygon != nullptr))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Supply exactly one of bbox and polygon");
    if (box)
    {
        const auto coords = json::array(*box);
        if (coords.Size() != 4) throw Exception(Status::ERROR_INVALID_ARGUMENT, "bbox needs four coordinates");
        auto &b = request.roi.bbox;
        json::decode(coords[0], b.x0); json::decode(coords[1], b.y0);
        json::decode(coords[2], b.x1); json::decode(coords[3], b.y1);
        if (b.x1 <= b.x0 || b.y1 <= b.y0) throw Exception(Status::ERROR_INVALID_ARGUMENT, "bbox must have positive area");
        request.roi.has_bbox = true;
    }
    else
    {
        for (const auto &vertex : json::array(*polygon))
        {
            const auto pair = json::array(vertex);
            if (pair.Size() != 2) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected [x, y] polygon vertex");
            auto &p = request.roi.polygon.emplace_back();
            json::decode(pair[0], p.x); json::decode(pair[1], p.y);
        }
        if (request.roi.polygon.size() < 3) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Polygon needs at least three vertices");
        request.roi.has_polygon = true;
    }
    json::read(node, "query_image_id", request.query_image_id);
    if (json::find(node, "exclude"))
    {
        if (json::find(node, "include_self"))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Use only one self-match policy");
        std::string exclude;
        json::read(node, "exclude", exclude);
        if (exclude == "roi")
            request.exclude = DinoExclusion::Roi;
        else if (exclude == "image")
            request.exclude = DinoExclusion::Image;
        else if (exclude != "none")
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected exclude: none, roi or image");
        if (request.exclude != DinoExclusion::None && request.query_image_id < 0)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Exclusion requires query_image_id");
    }
    else if (json::find(node, "include_self"))
    {
        bool include = true;
        json::read(node, "include_self", include);
        if (!include && request.query_image_id >= 0)
            request.exclude = DinoExclusion::Image;
    }
    json::read(node, "top_k", request.top_k);
    if (const auto *ids = json::find(node, "allowed_image_ids"); ids && !ids->IsNull())
        json::decode(*ids, request.allowed_image_ids.emplace());
    if (const auto *value = json::find(node, "deadline_ms"))
    {
        json::decode(*value, request.deadline_ms);
        if (request.deadline_ms <= 0) throw Exception(Status::ERROR_INVALID_ARGUMENT, "deadline_ms must be positive");
    }
    return request;
}
} // namespace

DinoSearchRequest dinoSearchRequestFromJson(const std::string &text)
{
    return parseRequest(json::parseJsonString(text, "DINO request"), "json-query");
}

std::vector<DinoSearchRequest> dinoSearchRequestsFromJson(const std::string &text)
{
    const auto doc = json::parseJsonString(text, "DINO batch");
    std::vector<DinoSearchRequest> requests;
    for (const auto &item : json::array(doc))
        requests.push_back(parseRequest(item, "batch-" + std::to_string(requests.size() + 1)));
    return requests;
}

std::string dinoSearchResponseToJson(const DinoSearchResponse &response)
{
    rapidjson::Document node(rapidjson::kObjectType);
    auto &a = node.GetAllocator();
    const auto rectToJson = [&](const DinoSearchRect &r) {
        json::Value box(rapidjson::kArrayType);
        for (auto v : {r.x0, r.y0, r.x1, r.y1}) box.PushBack(v, a);
        return box;
    };
    const auto candidatesToJson = [&](const std::vector<DinoCoarseCandidate> &candidates) {
        json::Value values(rapidjson::kArrayType);
        for (const auto &candidate : candidates)
        {
            json::Value item(rapidjson::kObjectType);
            json::add(item, "image_id", candidate.image_id, a);
            item.AddMember("bbox", rectToJson(candidate.bbox), a);
            values.PushBack(item, a);
        }
        return values;
    };
    json::add(node, "request_id", response.request_id, a);
    json::add(node, "status", priv::dinoStatusName(response.status), a);
    json::add(node, "decision", priv::dinoDecisionName(response.decision), a);
    json::add(node, "completed_candidates", response.completed_candidates, a);
    json::add(node, "total_candidates", response.total_candidates, a);

    json::Value results(rapidjson::kArrayType);
    for (const auto &item : response.results)
    {
        json::Value result(rapidjson::kObjectType);
        json::add(result, "image_id", item.image_id, a);
        result.AddMember("bbox", rectToJson(item.bbox), a);
        json::add(result, "score", item.score, a);
        json::add(result, "template_similarity", item.template_similarity, a);
        json::add(result, "query_coverage", item.query_coverage, a);
        json::add(result, "spatial_consistency", item.spatial_consistency, a);
        json::add(result, "coarse_sources", item.coarse_sources, a);
        results.PushBack(result, a);
    }
    node.AddMember("results", results, a);
    node.AddMember("region_candidates", candidatesToJson(response.region_candidates), a);
    node.AddMember("local_candidates", candidatesToJson(response.local_candidates), a);
    node.AddMember("coarse_candidates", candidatesToJson(response.coarse_candidates), a);
    node.AddMember("localized_candidates", candidatesToJson(response.localized_candidates), a);
    node.AddMember("verification_candidates", candidatesToJson(response.verification_candidates), a);
    json::add(node, "score_kind", response.score_kind, a);
    json::add(node, "verified_candidates", response.verified_candidates, a);

    json::Value timings(rapidjson::kObjectType);
    json::add(timings, "decode_ms", response.timings.decode_ms, a);
    json::add(timings, "query_extract_ms", response.timings.query_extract_ms, a);
    json::add(timings, "region_scan_ms", response.timings.region_scan_ms, a);
    json::add(timings, "local_scan_ms", response.timings.local_scan_ms, a);
    json::add(timings, "local_window_rescore_ms", response.timings.local_window_rescore_ms, a);
    json::add(timings, "fusion_ms", response.timings.fusion_ms, a);
    json::add(timings, "fine_extract_ms", response.timings.fine_extract_ms, a);
    json::add(timings, "fine_match_ms", response.timings.fine_match_ms, a);
    json::add(timings, "output_ms", response.timings.output_ms, a);
    json::add(timings, "queue_ms", response.timings.queue_ms, a);
    json::add(timings, "wall_ms", response.timings.wall_ms, a);
    node.AddMember("timings", timings, a);

    json::Value diagnostics(rapidjson::kObjectType);
    json::add(diagnostics, "scanned_region_descriptors", response.diagnostics.scanned_region_descriptors, a);
    json::add(diagnostics, "scanned_local_descriptors", response.diagnostics.scanned_local_descriptors, a);
    json::add(diagnostics, "retained_local_views", response.diagnostics.retained_local_views, a);
    json::add(diagnostics, "region_candidates", response.diagnostics.region_candidates, a);
    json::add(diagnostics, "local_candidates", response.diagnostics.local_candidates, a);
    json::add(diagnostics, "fused_candidates", response.diagnostics.fused_candidates, a);
    json::add(diagnostics, "view_count", response.diagnostics.view_count, a);
    json::add(diagnostics, "model_forwards", response.diagnostics.model_forwards, a);
    json::add(diagnostics, "cache_hits", response.diagnostics.cache_hits, a);
    json::add(diagnostics, "query_local_descriptors", response.diagnostics.query_local_descriptors, a);
    json::add(diagnostics, "query_valid_cells", response.diagnostics.query_valid_cells, a);
    json::add(diagnostics, "low_local_evidence", response.diagnostics.low_local_evidence, a);
    json::add(diagnostics, "outside_validated_profile", response.diagnostics.outside_validated_profile, a);
    json::add(diagnostics, "peak_rss_bytes", response.diagnostics.peak_rss_bytes, a);
    json::add(diagnostics, "gpu_allocated_peak_bytes", response.diagnostics.gpu_allocated_peak_bytes, a);
    json::add(diagnostics, "gpu_reserved_delta_peak_bytes", response.diagnostics.gpu_reserved_delta_peak_bytes, a);
    json::add(diagnostics, "similarity_backend", response.diagnostics.similarity_backend, a);
    json::add(diagnostics, "local_scan_compact", response.diagnostics.local_scan_compact, a);
    json::add(diagnostics, "query_local_selection", response.diagnostics.query_local_selection, a);
    node.AddMember("diagnostics", diagnostics, a);

    if (!response.message.empty())
    {
        json::add(node, "message", response.message, a);
    }

    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    node.Accept(writer);
    return {buffer.GetString(), buffer.GetSize()};
}

std::string dinoBuildReportToJson(const DinoBuildReport &report)
{
    rapidjson::Document node(rapidjson::kObjectType);
    auto &a = node.GetAllocator();
    json::add(node, "image_count", report.image_count, a);
    json::add(node, "failed_image_count", report.failed_image_count, a);
    json::add(node, "ready_with_errors", report.ready_with_errors, a);
    json::add(node, "view_count", report.view_count, a);
    json::add(node, "region_descriptor_count", report.region_descriptor_count, a);
    json::add(node, "local_descriptor_count", report.local_descriptor_count, a);
    json::add(node, "original_patch_count", report.original_patch_count, a);
    json::add(node, "index_bytes", report.index_bytes, a);
    json::add(node, "duration_ms", report.duration_ms, a);
    json::add(node, "failed_files", report.failed_files, a);
    json::add(node, "messages", report.messages, a);
    return json::dumpJson(node);
}

} // namespace irt::features
