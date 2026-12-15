/**
 * @file DinoProfile.cpp
 * @brief JSON profile validation and serialization.
 */

#include "DinoProfile.hpp"
#include "DinoPaths.hpp"
#include "JsonFields.hpp"

#include <algorithm>
#include <cmath>

namespace irt::features::priv {

namespace {

void requireFinite(const double value, const char *name)
{
    if (!std::isfinite(value))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Profile field %s must be finite", name);
    }
}

void requirePositive(const double value, const char *name)
{
    requireFinite(value, name);
    if (!(value > 0.0))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Profile field %s must be positive", name);
    }
}

void requireRange(const double value, const double low, const double high, const char *name)
{
    requireFinite(value, name);
    if (value < low || value > high)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Profile field %s must be within [%g, %g]", name, low,
                             high);
    }
}

} // namespace

void dinoValidateConfig(const DinoRegionSearchConfig &config)
{
    if (config.preset_id.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Preset id must not be empty");
    }
    if (config.model.model_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Model name must not be empty");
    }
    if (config.model.weights_id.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Model weights_id must not be empty");
    }
    config.runtime.model_runtime.validate();

    if (config.model.encoder_edge < 32)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Model encoder edge must be >= 32, explicit encoder_edge required");
    }
    const int patch_size = config.model.model_name.find("dinov3") != std::string::npos ? 16 : 14;
    if (config.model.encoder_edge % patch_size != 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Model encoder edge %d must be divisible by patch size %d",
                             config.model.encoder_edge, patch_size);
    }
    if (config.runtime.model_batch_size == 0U || config.runtime.model_batch_size > 64U)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Runtime model batch size must be within 1..64");
    }

    if (config.gallery_views.gallery_tile_edges.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery views requires at least one tile edge");
    }
    for (const auto edge : config.gallery_views.gallery_tile_edges)
    {
        if (edge < 32)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Gallery tile edge must be >= 32 pixels");
        }
    }
    requireRange(config.gallery_views.view_overlap, 0.0, 0.75, "view_overlap");

    if (config.descriptors.coarse_dimension < 1 || config.descriptors.coarse_dimension > 384)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Coarse dimension must be in 1..384");
    if (config.descriptors.local_representatives != 0 && config.descriptors.local_representatives != 64
        && config.descriptors.local_representatives != 128)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Local representatives must be 0, 64 or 128");
    if (config.fine_match.fine_verify_k > 256U)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Verification budget must be at most 256");
    if (config.descriptors.region_window_ratios.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Descriptors requires at least one window ratio");
    }
    for (const auto ratio : config.descriptors.region_window_ratios)
    {
        requireRange(ratio, 0.05, 1.0, "region_window_ratios");
    }
    requireRange(config.descriptors.region_window_stride_ratio, 0.05, 1.0, "region_window_stride_ratio");
    requireRange(config.descriptors.region_min_valid_fraction, 0.0, 1.0, "region_min_valid_fraction");
    requireRange(config.descriptors.merge_epsilon, 0.0, 1.0, "merge_epsilon");
    if (config.descriptors.max_leaf_side_patches < 1)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Descriptors max leaf side must be >= 1 patch");
    }

    if (config.diagnostics.validated_min_image_edge < 1
        || config.diagnostics.validated_max_image_edge <= config.diagnostics.validated_min_image_edge)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Diagnostics validated image edge range is invalid");
    }
    requirePositive(config.diagnostics.validated_min_target_short_px, "validated_min_target_short_px");
    requirePositive(config.diagnostics.validated_max_target_aspect, "validated_max_target_aspect");

    requireRange(config.coarse_scan.coarse_dedup_iou, 0.0, 1.0, "coarse_dedup_iou");
    requireRange(config.coarse_scan.coarse_dedup_area_ratio, 1.0, 64.0, "coarse_dedup_area_ratio");
    requireRange(config.fine_match.fine_template_scale_step, 1.01, 4.0, "fine_template_scale_step");
    if (config.fine_match.fine_refinement_rounds < 0 || config.fine_match.fine_refinement_rounds > 8)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Fine refinement rounds must be within 0..8");
    }

    if (config.query_features.query_roi_target_lengths.size() > 3)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "At most three query contexts are supported");
    if (config.query_features.query_roi_target_lengths.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Query features requires at least one ROI target length");
    }
    for (const auto length : config.query_features.query_roi_target_lengths)
    {
        requirePositive(length, "query_roi_target_lengths");
    }
    if (config.query_features.query_local_cells < 1 || config.query_features.query_local_cells > 4)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Query local cells must be within 1..4");
    }
    if (config.query_features.query_local_max_per_cell < 1 || config.query_features.query_local_max_per_cell > 2)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Query local max per cell must be within 1..2");
    }
    if (config.query_features.query_min_local_evidence < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Query min local evidence must be >= 0");
    }

    if (config.coarse_scan.region_topk == 0U || config.coarse_scan.channel_candidate_limit == 0U
        || config.coarse_scan.coarse_k == 0U || config.coarse_scan.final_k == 0U)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Coarse scan candidate quotas must be positive");
    }
    if (config.coarse_scan.coarse_k > config.coarse_scan.channel_candidate_limit)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Coarse scan coarse_k must not exceed channel_candidate_limit");
    }
    if (config.coarse_scan.final_k > config.coarse_scan.coarse_k)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Coarse scan final_k must not exceed coarse_k");
    }
    if (config.runtime.region_scan_block == 0U)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Runtime scan block must be positive");
    }

    requireRange(config.fine_match.fine_candidate_expand, 1.0, 4.0, "fine_candidate_expand");
    if (config.fine_match.fine_template_max_sizes < 1)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Fine template max sizes must be >= 1");
    }
    if (config.fine_match.fine_peaks_per_candidate < 1
        || config.fine_match.fine_peaks_per_candidate > kDinoMaxPeaksPerCandidate)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Fine peaks per candidate must be within 1..%d", kDinoMaxPeaksPerCandidate);
    }
    requireRange(config.fine_match.fine_match_cosine_threshold, -1.0, 1.0, "fine_match_cosine_threshold");
    requireRange(config.fine_match.fine_nms_iou, 0.0, 1.0, "fine_nms_iou");

    const double weight_sum = config.fine_match.score_weight_template + config.fine_match.score_weight_coverage
                            + config.fine_match.score_weight_consistency;
    if (std::abs(weight_sum - 1.0) > 1e-6)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Fine match score weights must sum to 1.0, got %g", weight_sum);
    }
    for (const auto weight : {config.fine_match.score_weight_template, config.fine_match.score_weight_coverage,
                              config.fine_match.score_weight_consistency})
    {
        requireRange(weight, 0.0, 1.0, "score weights");
    }

    if (config.decision.enable_decision_threshold)
    {
        requireRange(config.decision.decision_threshold, 0.0, 1.0, "decision_threshold");
    }
    if (config.runtime.query_deadline_ms <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Runtime query deadline must be positive");
    }
}

int dinoResolveEncoderEdge(const DinoRegionSearchConfig &config, const int patch_size)
{
    if (patch_size <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Backbone patch size must be positive");
    }
    if (config.model.encoder_edge <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Model encoder edge must be positive, explicit encoder_edge required");
    }
    if (config.model.encoder_edge % patch_size != 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Encoder edge %d must be divisible by backbone patch size %d", config.model.encoder_edge,
                             patch_size);
    }
    return config.model.encoder_edge;
}

} // namespace irt::features::priv

namespace irt::features {

void DinoRegionSearchConfig::validate() const
{
    priv::dinoValidateConfig(*this);
}

int DinoRegionSearchConfig::resolvedEncoderEdge(const int patch_size) const
{
    return priv::dinoResolveEncoderEdge(*this, patch_size);
}

namespace {
namespace json = irt::internal::json;
using json::decode;
using json::encode;
json::Value encode(const std::string &v, json::Allocator &a) { return json::encode(v, a); }

json::Value encode(const std::filesystem::path &v, json::Allocator &a) { return json::encode(priv::dinoPathToUtf8(v), a); }
void decode(const json::Value &v, std::filesystem::path &out)
{
    std::string path;
    json::decode(v, path);
    out = priv::dinoPathFromUtf8(path);
}
json::Value encode(const model::ModelRuntime &v, json::Allocator &a) { return json::encode(v.toString(), a); }
void decode(const json::Value &v, model::ModelRuntime &out)
{
    std::string name;
    json::decode(v, name);
    out = model::ModelRuntime(name);
}

json::Value encode(DinoConsistencyMode v, json::Allocator &a) { return json::encode(v == DinoConsistencyMode::Appearance ? "appearance" : "instance", a); }
void decode(const json::Value &v, DinoConsistencyMode &out)
{
    std::string name;
    json::decode(v, name);
    if (name == "appearance") out = DinoConsistencyMode::Appearance;
    else if (name == "instance") out = DinoConsistencyMode::Instance;
    else throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected appearance or instance, got '%s'", name.c_str());
}

json::Value encode(model::ModelPrecision v, json::Allocator &a)
{
    if (v == model::ModelPrecision::FP8)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "DinoRegionSearch does not support FP8 precision");
    return json::encode(v == model::ModelPrecision::FP16 ? "fp16" : "fp32", a);
}
void decode(const json::Value &v, model::ModelPrecision &out)
{
    std::string name;
    json::decode(v, name);
    if (name == "fp16") out = model::ModelPrecision::FP16;
    else if (name == "fp32") out = model::ModelPrecision::FP32;
    else throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected fp16 or fp32, got '%s'", name.c_str());
}

json::Value encode(irt::PreprocessBackend v, json::Allocator &a)
{
    return json::encode(v == irt::PreprocessBackend::CPU ? "cpu" : "cuda", a);
}

void decode(const json::Value &v, irt::PreprocessBackend &out)
{
    std::string name;
    json::decode(v, name);
    out = irt::parsePreprocessBackend(name);
}
json::Value encode(DinoScanBackend v, json::Allocator &a) { return json::encode(v == DinoScanBackend::Cpu ? "cpu" : "cuda", a); }
void decode(const json::Value &v, DinoScanBackend &out)
{
    std::string name;
    json::decode(v, name);
    if (name == "cpu") out = DinoScanBackend::Cpu;
    else if (name == "cuda") out = DinoScanBackend::Cuda;
    else throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected cpu or cuda, got '%s'", name.c_str());
}

template<class Config, class Group>
void profileGroups(Config &c, Group group)
{
    group("model", [&](auto field) {
        field("model_name", c.model.model_name);
        field("weights_file", c.model.weights_file);
        field("weights_id", c.model.weights_id);
        field("encoder_edge", c.model.encoder_edge);
    });
    group("gallery_views", [&](auto field) {
        field("gallery_tile_edges", c.gallery_views.gallery_tile_edges);
        field("view_overlap", c.gallery_views.view_overlap);
    });
    group("descriptors", [&](auto field) {
        field("region_window_ratios", c.descriptors.region_window_ratios);
        field("region_window_stride_ratio", c.descriptors.region_window_stride_ratio);
        field("region_min_valid_fraction", c.descriptors.region_min_valid_fraction);
        field("coarse_dimension", c.descriptors.coarse_dimension);
        field("local_representatives", c.descriptors.local_representatives);
        field("merge_enabled", c.descriptors.merge_enabled);
        field("merge_epsilon", c.descriptors.merge_epsilon);
        field("max_leaf_side_patches", c.descriptors.max_leaf_side_patches);
        field("quantize_int8", c.descriptors.quantize_int8);
    });
    group("query_features", [&](auto field) {
        field("query_roi_target_lengths", c.query_features.query_roi_target_lengths);
        field("query_local_cells", c.query_features.query_local_cells);
        field("query_local_max_per_cell", c.query_features.query_local_max_per_cell);
        field("query_min_local_evidence", c.query_features.query_min_local_evidence);
    });
    group("coarse_scan", [&](auto field) {
        field("region_topk", c.coarse_scan.region_topk);
        field("channel_candidate_limit", c.coarse_scan.channel_candidate_limit);
        field("coarse_k", c.coarse_scan.coarse_k);
        field("coarse_dedup_iou", c.coarse_scan.coarse_dedup_iou);
        field("coarse_dedup_area_ratio", c.coarse_scan.coarse_dedup_area_ratio);
        field("final_k", c.coarse_scan.final_k);
    });
    group("fine_match", [&](auto field) {
        field("fine_verify_k", c.fine_match.fine_verify_k);
        field("fine_candidate_expand", c.fine_match.fine_candidate_expand);
        field("fine_template_scale_step", c.fine_match.fine_template_scale_step);
        field("fine_template_max_sizes", c.fine_match.fine_template_max_sizes);
        field("fine_peaks_per_candidate", c.fine_match.fine_peaks_per_candidate);
        field("fine_refinement_rounds", c.fine_match.fine_refinement_rounds);
        field("supplement_thin_templates", c.fine_match.supplement_thin_templates);
        field("fine_match_cosine_threshold", c.fine_match.fine_match_cosine_threshold);
        field("fine_nms_iou", c.fine_match.fine_nms_iou);
        field("consistency_mode", c.fine_match.consistency_mode);
        field("score_weight_template", c.fine_match.score_weight_template);
        field("score_weight_coverage", c.fine_match.score_weight_coverage);
        field("score_weight_consistency", c.fine_match.score_weight_consistency);
    });
    group("decision", [&](auto field) {
        field("enable_decision_threshold", c.decision.enable_decision_threshold);
        field("decision_threshold", c.decision.decision_threshold);
    });
    group("runtime",
          [&](auto field)
          {
              field("preprocess_backend", c.runtime.preprocess_backend);
              field("model_runtime", c.runtime.model_runtime);
              field("model_precision", c.runtime.model_precision);
              field("model_batch_size", c.runtime.model_batch_size);
              field("query_deadline_ms", c.runtime.query_deadline_ms);
              field("region_scan_block", c.runtime.region_scan_block);
              field("scan_backend", c.runtime.scan_backend);
          });
    group("diagnostics", [&](auto field) {
        field("validated_min_image_edge", c.diagnostics.validated_min_image_edge);
        field("validated_max_image_edge", c.diagnostics.validated_max_image_edge);
        field("validated_min_target_short_px", c.diagnostics.validated_min_target_short_px);
        field("validated_max_target_aspect", c.diagnostics.validated_max_target_aspect);
    });
}
} // namespace

std::string dinoConfigToJson(const DinoRegionSearchConfig &config)
{
    rapidjson::Document doc(rapidjson::kObjectType);
    auto &a = doc.GetAllocator();
    json::add(doc, "preset_id", config.preset_id, a);
    profileGroups(config, [&](const auto &key, auto fields) {
        json::Value group(rapidjson::kObjectType);
        fields([&](const auto &name, const auto &v) { group.AddMember(rapidjson::StringRef(name), encode(v, a), a); });
        doc.AddMember(rapidjson::StringRef(key), group, a);
    });
    return json::dumpJson(doc);
}

DinoRegionSearchConfig dinoConfigFromJson(const std::string &text)
{
    const auto doc = json::parseJsonString(text, "DINO profile");
    DinoRegionSearchConfig config;
    json::read(doc, "preset_id", config.preset_id);
    profileGroups(config, [&](const char *key, auto fields) {
        if (const auto *group = json::find(doc, key))
            fields([&](const char *name, auto &v) { if (const auto *field = json::find(*group, name)) decode(*field, v); });
    });
    config.validate();
    return config;
}

} // namespace irt::features
