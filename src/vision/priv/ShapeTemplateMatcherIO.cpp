#include "ShapeTemplateMatcherIO.hpp"
#include "JsonHelpers.hpp"

#include <cmath>
#include <type_traits>
#include <utility>

namespace fs = std::filesystem;

namespace irt::vision::detail {
namespace {

void validateScoreRange(float value, const char *name)
{
    if (!std::isfinite(value) || value < 0.0f || value > 100.0f)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s must be finite and in [0, 100]", name);
    }
}

void visitConfig(auto &value, auto field)
{
    field("num_features", value.num_features);
    field("min_features", value.min_features);
    field("weak_threshold", value.weak_threshold);
    field("strong_threshold", value.strong_threshold);
    field("max_label_difference", value.max_label_difference);
    field("match_threshold", value.match_threshold);
    field("nms_threshold", value.nms_threshold);
    field("max_results", value.max_results);
    field("scan_step", value.scan_step);
    field("max_parallelism", value.max_parallelism);
    field("min_feature_distance", value.min_feature_distance);
    field("use_gaussian_gradient", value.use_gaussian_gradient);
    field("use_orientation_histogram", value.use_orientation_histogram);
    field("use_edge_nms", value.use_edge_nms);
    field("use_edge_connectivity", value.use_edge_connectivity);
    field("use_polarity_invariant", value.use_polarity_invariant);
    field("use_spatial_spread", value.use_spatial_spread);
    field("reuse_base_features_for_variants", value.reuse_base_features_for_variants);
}

void visitTemplate(auto &value, auto field)
{
    field("template_id", value.template_id);
    field("width", value.width);
    field("height", value.height);
    field("template_width", value.template_width);
    field("template_height", value.template_height);
    field("tl_x", value.tl_x);
    field("tl_y", value.tl_y);
    field("angle_degrees", value.angle_degrees);
    field("scale", value.scale);
}

void visitFeature(auto &value, auto field)
{
    field("x", value.x);
    field("y", value.y);
    field("label", value.label);
    field("angle_degrees", value.angle_degrees);
}

auto writeFields(rapidjson::Value &object, rapidjson::Document::AllocatorType &allocator)
{
    return [&](const char *key, auto value) { object.AddMember(rapidjson::StringRef(key), value, allocator); };
}

auto readFields(const rapidjson::Value &object)
{
    return [&](const char *key, auto &value) { value = object[key].Get<std::decay_t<decltype(value)>>(); };
}

} // namespace

void validateShapeTemplateConfig(const ShapeTemplateMatcherConfig &config, const ShapeTemplateMatcherKernel &kernel)
{
    if (config.num_features <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ShapeTemplateMatcher num_features must be positive");
    }
    if (config.min_features <= 0 || config.min_features > config.num_features)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher min_features must be positive and <= num_features");
    }
    if (!std::isfinite(config.weak_threshold) || config.weak_threshold < 0.0f)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher weak_threshold must be finite and non-negative");
    }
    if (!std::isfinite(config.strong_threshold) || config.strong_threshold < 0.0f)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher strong_threshold must be finite and non-negative");
    }
    if (config.max_label_difference < 0 || config.max_label_difference > 4)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher max_label_difference must be in [0, 4]");
    }
    validateScoreRange(config.match_threshold, "ShapeTemplateMatcher match_threshold");
    if (!std::isfinite(config.nms_threshold) || config.nms_threshold > 1.0f)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher nms_threshold must be finite and <= 1");
    }
    if (config.max_results < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher max_results must be non-negative");
    }
    if (config.scan_step <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "ShapeTemplateMatcher scan_step must be positive");
    }
    if (config.max_parallelism < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher max_parallelism must be non-negative");
    }
    if (config.max_training_parallelism < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher max_training_parallelism must be non-negative");
    }
    if (!std::isfinite(config.min_feature_distance) || config.min_feature_distance < 0.0f)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "ShapeTemplateMatcher min_feature_distance must be finite and non-negative");
    }
    if (!kernel.supportsApproximatePreprocessing()
        && (config.use_gaussian_gradient || config.use_orientation_histogram || config.use_edge_nms
            || config.use_edge_connectivity || config.use_spatial_spread || config.reuse_base_features_for_variants))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Approximate preprocessing requires the AVX2 implementation");
}

static void validateShapeTemplateInfo(const ShapeTemplateInfo &info, int min_features)
{
    if (info.width <= 0 || info.height <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Loaded template has invalid size");
    }
    if (static_cast<int>(info.features.size()) < min_features)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Loaded template has too few features");
    }
    if (info.template_width <= 0 || info.template_height <= 0 || info.template_width < info.width
        || info.template_height < info.height)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Loaded template has invalid canvas size");
    }
    if (!std::isfinite(info.angle_degrees) || !std::isfinite(info.scale) || info.scale <= 0.0f)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Loaded template has invalid variant metadata");
    }
    for (const auto &feature : info.features)
    {
        if (feature.x < 0 || feature.x >= info.width || feature.y < 0 || feature.y >= info.height)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Loaded template feature is out of bounds");
        }
        if (feature.label < 0 || feature.label > 7 || !std::isfinite(feature.angle_degrees))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Loaded template feature label is invalid");
        }
    }
}

void saveShapeTemplateJson(const fs::path &path, const ShapeTemplateMatcherConfig &config,
                           const std::vector<ShapeTemplateInfo> &templates)
{
    rapidjson::Document doc(rapidjson::kObjectType);
    auto &alloc = doc.GetAllocator();
    rapidjson::Value settings(rapidjson::kObjectType), items(rapidjson::kArrayType);
    visitConfig(config, writeFields(settings, alloc));
    doc.AddMember("config", settings, alloc);
    for (const auto &templ : templates)
    {
        rapidjson::Value item(rapidjson::kObjectType), features(rapidjson::kArrayType);
        visitTemplate(templ, writeFields(item, alloc));
        for (const auto &feature : templ.features)
        {
            rapidjson::Value point(rapidjson::kObjectType);
            visitFeature(feature, writeFields(point, alloc));
            features.PushBack(point, alloc);
        }
        item.AddMember("features", features, alloc);
        items.PushBack(item, alloc);
    }
    doc.AddMember("templates", items, alloc);
    internal::json::writeJsonFile(path, doc);
}

void loadShapeTemplateJson(const fs::path &path, ShapeTemplateMatcherConfig &config,
                           std::vector<ShapeTemplateInfo> &templates, const ShapeTemplateMatcherKernel &kernel)
{
    const auto doc = internal::json::parseJsonFile(path);
    auto next_config = config;
    visitConfig(next_config, readFields(doc["config"]));
    validateShapeTemplateConfig(next_config, kernel);
    std::vector<ShapeTemplateInfo> loaded;
    for (const auto &item : doc["templates"].GetArray())
    {
        auto &templ = loaded.emplace_back();
        visitTemplate(templ, readFields(item));
        for (const auto &point : item["features"].GetArray())
            visitFeature(templ.features.emplace_back(), readFields(point));
        validateShapeTemplateInfo(templ, next_config.min_features);
    }
    config = next_config;
    templates = std::move(loaded);
}

} // namespace irt::vision::detail
