#include "priv/ImageSession.hpp"

#include <inferrt/model/InstanceSegmenter.hpp>

#include <algorithm>
#include <cmath>
#include <string_view>

namespace irt {
namespace {
void validate(bool ok, const char *message)
{
    if (!ok)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, message);
}

PreprocessSpec prepareObjects(cv::Size size, std::span<const TensorInfo> ports, bool masks)
{
    const auto has = [&](std::string_view name)
    {
        return std::any_of(ports.begin(), ports.end(), [&](const auto &p) { return p.name == name; });
    };
    validate(!ports.empty(), "Missing object model outputs");
    const size_t heads = ports.size() - (masks ? 1 : 0);
    validate(heads >= 1 && heads <= 3, "Unsupported object model outputs");
    const bool rf = heads == 2;
    if (rf)
        validate(has("dets") && has("labels") && (!masks || has("masks")), "Expected RF-DETR output names");
    else
    {
        if (ports.size() != 1 || !has("output"))
            for (size_t i = 0; i < heads; ++i) validate(has("output" + std::to_string(i)), "Expected YOLO output names");
        if (masks)
            validate(has(heads == 1 ? "output1" : "proto"), "Expected YOLO mask prototypes");
    }
    return detectionPreprocess(size, rf);
}

struct ObjectSession
{
    DetectionOptions          options;
    model::priv::ImageSession session;

    template<class Config>
    ObjectSession(const std::string &path, Config &config, bool masks)
        : options(std::move(config.options))
        , session(path, {config.runtime, config.model, config.max_batch, options.input_size, options.classes,
                         config.precision, config.strict_precision},
                  [masks](cv::Size size, std::span<const TensorInfo> ports)
                  { return prepareObjects(size, ports, masks); })
    {
        options.input_size = session.inputSize();
    }

    template<class Decode>
    auto run(std::span<const cv::Mat> images, std::optional<float> min_score, Decode decode)
    {
        validate(!min_score || (*min_score >= 0 && *min_score <= 1), "Expected min_score in [0,1]");
        const auto            batch = session.run(images);
        std::vector<cv::Size> sizes;
        sizes.reserve(images.size());
        for (const auto &image : images) sizes.push_back(image.size());
        std::vector<DetectionTensor> tensors;
        for (const auto &output : batch.outputs)
            tensors.push_back({output.info.name, output.info.desc.shape, output.values});
        if (!min_score)
            return decode(tensors, sizes, options);
        auto request      = options;
        request.min_score = *min_score;
        return decode(tensors, sizes, request);
    }
};

void validateOptions(const DetectionOptions &o)
{
    validate(
        o.min_score >= 0 && o.min_score <= 1 && o.nms_threshold >= 0 && o.nms_threshold <= 1 && o.max_detections > 0,
        "Invalid detector configuration");
}

} // namespace

struct Detector::Impl : ObjectSession
{
    Impl(const std::string &path, DetectorConfig &config)
        : ObjectSession(path, config, false)
    {
    }
};

Detector Detector::load(const std::string &path, DetectorConfig config)
{
    validateOptions(config.options);
    return Detector(std::make_unique<Impl>(path, config));
}

Detector::Detector(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl))
{
}

Detector::~Detector()                               = default;
Detector::Detector(Detector &&) noexcept            = default;
Detector &Detector::operator=(Detector &&) noexcept = default;

cv::Size Detector::inputSize() const
{
    return impl_->options.input_size;
}

ExecutionSummary Detector::executionSummary() const
{
    return impl_->session.executionSummary();
}

std::string Detector::explain() const
{
    return impl_->session.explain();
}

std::vector<Detections> Detector::detectBatch(std::span<const cv::Mat> images, std::optional<float> min_score)
{
    return impl_->run(images, min_score, decodeDetections);
}

Detections Detector::detect(const cv::Mat &image, std::optional<float> min_score)
{
    auto result = detectBatch({&image, 1}, min_score);
    return std::move(result.front());
}

struct InstanceSegmenter::Impl : ObjectSession
{
    float threshold;

    Impl(const std::string &path, InstanceSegmenterConfig &config)
        : ObjectSession(path, config, true)
        , threshold(config.mask_threshold)
    {
    }
};

InstanceSegmenter InstanceSegmenter::load(const std::string &path, InstanceSegmenterConfig config)
{
    validateOptions(config.options);
    validate(std::isfinite(config.mask_threshold), "Invalid mask threshold");
    return InstanceSegmenter(std::make_unique<Impl>(path, config));
}

InstanceSegmenter::InstanceSegmenter(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl))
{
}

InstanceSegmenter::~InstanceSegmenter()                                        = default;
InstanceSegmenter::InstanceSegmenter(InstanceSegmenter &&) noexcept            = default;
InstanceSegmenter &InstanceSegmenter::operator=(InstanceSegmenter &&) noexcept = default;

cv::Size InstanceSegmenter::inputSize() const
{
    return impl_->options.input_size;
}

ExecutionSummary InstanceSegmenter::executionSummary() const
{
    return impl_->session.executionSummary();
}

std::string InstanceSegmenter::explain() const
{
    return impl_->session.explain();
}

std::vector<Instances> InstanceSegmenter::segmentBatch(std::span<const cv::Mat> images, std::optional<float> min_score)
{
    return impl_->run(images, min_score, [this](const auto &tensors, const auto &sizes, const auto &options)
                      { return decodeInstances(tensors, sizes, options, impl_->threshold); });
}

Instances InstanceSegmenter::segment(const cv::Mat &image, std::optional<float> min_score)
{
    auto result = segmentBatch({&image, 1}, min_score);
    return std::move(result.front());
}

model::internal::ImageTaskSource model::internal::ImageTaskSource::from(const Detector &task, DetectionOptions &options)
{
    options = task.impl_->options;
    return task.impl_->session.source();
}

model::internal::ImageTaskSource model::internal::ImageTaskSource::from(const InstanceSegmenter &task,
                                                                        DetectionOptions &options, float &threshold)
{
    options   = task.impl_->options;
    threshold = task.impl_->threshold;
    return task.impl_->session.source();
}

} // namespace irt
