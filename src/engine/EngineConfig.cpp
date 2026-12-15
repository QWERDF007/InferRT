#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/EngineConfig.hpp>
#include <inferrt/model/ModelRuntime.hpp>
#include <inferrt/util/String.hpp>

#include "JsonHelpers.hpp"

#include <algorithm>
#include <initializer_list>
#include <string_view>
#include <type_traits>
#include <utility>

namespace irt::engine {
namespace {

using Json = rapidjson::Value;

const Json *field(const Json &object, const char *key)
{
    const auto it = object.FindMember(key);
    return it == object.MemberEnd() ? nullptr : &it->value;
}

const Json &section(const Json &object, const char *key)
{
    static const Json empty(rapidjson::kObjectType);
    if (const auto *value = field(object, key))
    {
        if (!value->IsObject())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "%s must be an object", key);
        return *value;
    }
    return empty;
}

const Json *first(std::initializer_list<const Json *> values)
{
    for (const auto *value : values)
        if (value) return value;
    return nullptr;
}

void rejectUnknownKeys(const Json &object, std::string_view section_name,
                       std::initializer_list<std::string_view> allowed)
{
    for (auto it = object.MemberBegin(); it != object.MemberEnd(); ++it)
    {
        const std::string_view key(it->name.GetString(), it->name.GetStringLength());
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT,
                            "Unknown engine configuration key '%.*s' in section '%.*s'",
                            static_cast<int>(key.size()), key.data(),
                            static_cast<int>(section_name.size()), section_name.data());
        }
    }
}

template<class T>
T scalar(const Json &value)
{
    if constexpr (std::is_same_v<T, std::string>)
    {
        if (value.IsString()) return {value.GetString(), value.GetStringLength()};
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        if (value.IsNumber()) return value.GetFloat();
    }
    else if (value.Is<T>())
    {
        return value.Get<T>();
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid engine configuration value");
}

template<class T>
void read(const Json *value, T &target)
{
    if (value) target = scalar<T>(*value);
}

template<class T>
void read(const Json *value, std::vector<T> &target)
{
    if (!value) return;
    if (!value->IsArray()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected an array in engine configuration");
    target.clear();
    target.reserve(value->Size());
    for (const auto &item : value->GetArray()) target.push_back(scalar<T>(item));
}

template<class E>
void read(const Json *value, E &target, std::initializer_list<std::pair<std::string_view, E>> names)
{
    if (!value) return;
    const auto text = util::toLower(scalar<std::string>(*value));
    for (const auto &[name, option] : names)
    {
        if (text == name)
        {
            target = option;
            return;
        }
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unknown engine configuration option: %s", text.c_str());
}

void readPreprocess(const Json &input, const Json &p, PreprocessSpec &spec)
{
    rejectUnknownKeys(input, "input",
                      {"width", "height", "channels", "source_channels", "src_color", "source_color", "dst_color",
                       "destination_color", "mean", "stddev", "std", "source_width", "source_height",
                       "max_source_width", "max_source_height", "pad_value", "scale", "output_layout", "output_dtype"});
    rejectUnknownKeys(p, "preprocess",
                      {"input_channels", "channels", "source_channels", "src_color", "source_color", "dst_color",
                       "destination_color", "mean", "stddev", "std", "backend", "interpolation", "padding_mode",
                       "padding", "letterbox", "padding_alignment", "alignment", "source_width", "source_height",
                       "max_source_width", "max_source_height", "pad_value", "pad_after_normalize",
                       "padding_after_normalize", "scale", "output_layout", "output_dtype", "normalize", "output"});
    const auto &normalize = section(p, "normalize");
    const auto &output = section(p, "output");
    rejectUnknownKeys(normalize, "preprocess.normalize", {"mean", "stddev", "std", "scale"});
    rejectUnknownKeys(output, "preprocess.output", {"layout", "dtype"});
    read(field(input, "width"), spec.input_width);
    read(field(input, "height"), spec.input_height);
    read(first({field(p, "input_channels"), field(p, "channels"), field(input, "channels")}), spec.input_channels);
    read(first({field(p, "source_channels"), field(input, "source_channels")}), spec.source_channels);

    const auto *src = first({field(p, "src_color"), field(p, "source_color"), field(input, "src_color"), field(input, "source_color")});
    const auto *dst = first({field(p, "dst_color"), field(p, "destination_color"), field(input, "dst_color"), field(input, "destination_color")});
    if (!src && !dst && spec.input_channels == 1) spec.src_color = spec.dst_color = ColorFormat::GRAY;
    if (!src && !dst && spec.input_channels == 4)
    {
        spec.src_color = ColorFormat::BGRA;
        spec.dst_color = ColorFormat::RGBA;
    }
    const std::initializer_list<std::pair<std::string_view, ColorFormat>> colors = {
        {"bgr", ColorFormat::BGR}, {"rgb", ColorFormat::RGB}, {"gray", ColorFormat::GRAY}, {"grey", ColorFormat::GRAY},
        {"gray8", ColorFormat::GRAY}, {"grey8", ColorFormat::GRAY}, {"bgra", ColorFormat::BGRA}, {"rgba", ColorFormat::RGBA}};
    read(src, spec.src_color, colors);
    read(dst, spec.dst_color, colors);
    if (spec.input_channels == 1 || spec.input_channels == 4)
    {
        spec.mean.assign(spec.input_channels, 0.0f);
        spec.stddev.assign(spec.input_channels, 1.0f);
    }
    read(first({field(p, "mean"), field(normalize, "mean"), field(input, "mean")}), spec.mean);
    read(first({field(p, "stddev"), field(p, "std"), field(normalize, "stddev"), field(normalize, "std"), field(input, "stddev"), field(input, "std")}), spec.stddev);
    read(field(p, "backend"), spec.backend, {{"cpu", PreprocessBackend::CPU}, {"cuda", PreprocessBackend::CUDA}, {"gpu", PreprocessBackend::CUDA}});
    read(field(p, "interpolation"), spec.interpolation, {{"nearest", Interpolation::Nearest}, {"nearest_neighbor", Interpolation::Nearest},
         {"linear", Interpolation::Linear}, {"bilinear", Interpolation::Linear}, {"cubic", Interpolation::Cubic},
         {"bicubic", Interpolation::Cubic}, {"area", Interpolation::Area}});
    const auto *padding = first({field(p, "padding_mode"), field(p, "padding")});
    read(padding, spec.padding_mode, {{"direct_resize", PaddingMode::DirectResize}, {"resize", PaddingMode::DirectResize}, {"direct", PaddingMode::DirectResize},
         {"letterbox", PaddingMode::Letterbox}, {"letter_box", PaddingMode::Letterbox}, {"center_crop", PaddingMode::CenterCrop},
         {"centercrop", PaddingMode::CenterCrop}, {"crop", PaddingMode::CenterCrop}});
    if (const auto *letterbox = field(p, "letterbox"))
    {
        const auto mode = scalar<bool>(*letterbox) ? PaddingMode::Letterbox : PaddingMode::DirectResize;
        if (padding && spec.padding_mode != mode)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "preprocess.letterbox conflicts with preprocess.padding_mode");
        spec.padding_mode = mode;
    }
    read(first({field(p, "padding_alignment"), field(p, "alignment")}), spec.padding_alignment,
         {{"center", PaddingAlignment::Center}, {"centre", PaddingAlignment::Center}, {"top_left", PaddingAlignment::TopLeft},
          {"topleft", PaddingAlignment::TopLeft}, {"top-left", PaddingAlignment::TopLeft}});
    read(first({field(p, "source_width"), field(input, "source_width")}), spec.source_width);
    read(first({field(p, "source_height"), field(input, "source_height")}), spec.source_height);
    read(first({field(p, "max_source_width"), field(input, "max_source_width")}), spec.max_source_width);
    read(first({field(p, "max_source_height"), field(input, "max_source_height")}), spec.max_source_height);
    read(first({field(p, "pad_value"), field(input, "pad_value")}), spec.pad_value);
    read(first({field(p, "pad_after_normalize"), field(p, "padding_after_normalize")}), spec.pad_after_normalize);
    read(first({field(p, "scale"), field(normalize, "scale"), field(input, "scale")}), spec.scale);
    read(first({field(p, "output_layout"), field(output, "layout"), field(input, "output_layout")}), spec.output_layout,
         {{"nchw", TensorLayout::NCHW}, {"chw", TensorLayout::CHW}});
    read(first({field(p, "output_dtype"), field(output, "dtype"), field(input, "output_dtype")}), spec.output_dtype,
         {{"float32", TensorDataType::F32}, {"f32", TensorDataType::F32}, {"fp32", TensorDataType::F32}});
}

} // namespace

const irt::PreprocessSpec &EngineConfig::preprocessSpec() const noexcept
{
    return preprocess;
}

EngineConfig EngineConfig::load(const std::filesystem::path &path)
{
    const auto root = internal::json::parseJsonFile(path);
    if (!root.IsObject()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Engine configuration must be an object");
    rejectUnknownKeys(root, "root", {"model", "input", "preprocess", "batch", "runtime"});
    const auto &model = section(root, "model");
    rejectUnknownKeys(model, "model", {"name", "engine", "output_tensors", "feature_tensors", "feature_only", "runtime"});
    EngineConfig config;
    read(field(model, "name"), config.model_name);
    std::string engine;
    read(field(model, "engine"), engine);
    if (!engine.empty()) config.engine_file = path.parent_path() / std::filesystem::u8path(engine);
    read(field(model, "output_tensors"), config.output_tensor_names);
    read(field(model, "feature_tensors"), config.feature_tensor_names);
    read(field(model, "feature_only"), config.feature_only);
    if (const auto *value = field(model, "runtime"))
    {
        const auto parsed = irt::model::ModelRuntime::parse(scalar<std::string>(*value));
        parsed.validate();
        config.runtime   = parsed;
        config.device_id = parsed.deviceId();
    }

    readPreprocess(section(root, "input"), section(root, "preprocess"), config.preprocess);
    if (!field(root, "batch")) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing batch configuration");
    const auto &batch = section(root, "batch");
    rejectUnknownKeys(batch, "batch", {"min", "opt", "max", "max_wait_us"});
    read(field(batch, "min"), config.min_batch_size);
    config.opt_batch_size = config.min_batch_size;
    read(field(batch, "opt"), config.opt_batch_size);
    config.max_batch_size = config.opt_batch_size;
    read(field(batch, "max"), config.max_batch_size);
    if (const auto *wait = field(batch, "max_wait_us")) config.max_wait = std::chrono::microseconds(scalar<int64_t>(*wait));

    const auto &r = section(root, "runtime");
    rejectUnknownKeys(r, "runtime",
                      {"execution_slots", "queue_capacity", "queue_policy", "cpu_preprocess_workers",
                       "cpu_postprocess_workers", "pinned_input_tickets", "pinned_output_tickets",
                       "pinned_memory_limit_bytes", "device_memory_limit_bytes", "fault_history_capacity",
                       "device_ids", "preferred_batch_sizes", "static_batch_policy"});
    read(field(r, "execution_slots"), config.execution_slots);
    read(field(r, "queue_capacity"), config.queue_capacity);
    read(field(r, "queue_policy"), config.queue_policy, {{"reject", QueuePolicy::Reject}, {"block", QueuePolicy::Block},
         {"drop_oldest", QueuePolicy::DropOldest}, {"drop_newest", QueuePolicy::DropNewest}});
    read(field(r, "cpu_preprocess_workers"), config.cpu_preprocess_workers);
    read(field(r, "cpu_postprocess_workers"), config.cpu_postprocess_workers);
    read(field(r, "pinned_input_tickets"), config.pinned_input_tickets);
    read(field(r, "pinned_output_tickets"), config.pinned_output_tickets);
    read(field(r, "pinned_memory_limit_bytes"), config.pinned_memory_limit_bytes);
    read(field(r, "device_memory_limit_bytes"), config.device_memory_limit_bytes);
    read(field(r, "fault_history_capacity"), config.fault_history_capacity);
    read(field(r, "device_ids"), config.device_ids);
    read(field(r, "preferred_batch_sizes"), config.preferred_batch_sizes);
    read(field(r, "static_batch_policy"), config.static_batch_policy, {{"reject", StaticBatchPolicy::Reject}, {"pad", StaticBatchPolicy::Pad}});
    config.validate();
    return config;
}

int EngineConfig::resolvedDeviceId() const noexcept
{
    return runtime.isCpu() ? 0 : (device_id != 0 ? device_id : runtime.deviceId());
}

void EngineConfig::validate() const
{
    validate(true);
}

void EngineConfig::validate(const bool require_engine_file) const
{
    const auto &preprocess_spec = preprocessSpec();
    preprocess_spec.validate();
    runtime.validate();
#if !INFERRT_ENABLE_CUDA
    if (!runtime.isCpu())
    {
        throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                             "GPU runtime execution is unavailable in a CPU-only build");
    }
    if (preprocess_spec.backend == PreprocessBackend::CUDA)
    {
        throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                             "CUDA preprocessing is unavailable in a CPU-only build");
    }
#endif

    if (model_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "model_name must not be empty");
    }
    if (require_engine_file && engine_file.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "engine_file must not be empty");
    }
    for (const auto &name : output_tensor_names)
    {
        if (name.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "model.output_tensors must not contain empty names");
        }
    }
    for (const auto &name : feature_tensor_names)
    {
        if (name.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "model.feature_tensors must not contain empty names");
        }
    }
    if (feature_only && (feature_tensor_names.empty() || output_tensor_names.size() != feature_tensor_names.size()))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "feature-only engine requires matching model.output_tensors and model.feature_tensors");
    }
    if (!feature_only && !feature_tensor_names.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "model.feature_tensors requires model.feature_only=true");
    }
    if (device_id < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "device_id must be non-negative");
    }
    if (device_ids.empty() && !runtime.isCpu() && device_id != 0 && runtime.deviceId() != 0 && device_id != runtime.deviceId())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "device_id conflicts with runtime GPU id");
    }
    std::vector<int> configured_devices = device_ids;
    if (configured_devices.empty())
    {
        configured_devices.push_back(resolvedDeviceId());
    }
    for (const int id : configured_devices)
    {
        if (id < 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "device_ids must contain non-negative ids");
        }
        if (std::count(configured_devices.begin(), configured_devices.end(), id) != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "device_ids must not contain duplicates");
        }
    }
    if (preprocess_spec.input_width <= 0 || preprocess_spec.input_height <= 0 || preprocess_spec.input_channels <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "input width/height/channels must be positive");
    }
    if (min_batch_size <= 0 || min_batch_size > opt_batch_size || opt_batch_size > max_batch_size)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid batch range: min=%d opt=%d max=%d",
                             min_batch_size, opt_batch_size, max_batch_size);
    }
    if (max_wait.count() < 0 || execution_slots == 0 || queue_capacity == 0 || cpu_preprocess_workers == 0
        || cpu_postprocess_workers == 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid runtime capacity configuration");
    }
    switch (queue_policy)
    {
    case QueuePolicy::Reject:
    case QueuePolicy::Block:
    case QueuePolicy::DropOldest:
    case QueuePolicy::DropNewest:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid queue policy");
    }
    switch (static_batch_policy)
    {
    case StaticBatchPolicy::Reject:
    case StaticBatchPolicy::Pad:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid static batch policy");
    }
    for (const int batch_size : preferred_batch_sizes)
    {
        if (batch_size <= 0 || batch_size > max_batch_size)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "preferred batch size must be in [1, max_batch_size]");
        }
    }
}

} // namespace irt::engine
