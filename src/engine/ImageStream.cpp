#include <ImageTaskSource.hpp>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/engine/ImageStream.hpp>

#include <deque>
#include <mutex>

namespace irt::engine {
using model::internal::ImageTaskSource;

namespace detail {
class ImageQueue
{
public:
    std::mutex                                      mutex;
    std::shared_ptr<InferenceEngine>                engine;
    std::deque<std::shared_future<InferenceResult>> pending;
    PreprocessSpec                                 preprocess;
    size_t                                          limit;
    EngineMetricsSnapshot                           final_metrics;
};

ImageTicket enqueue(ImageQueue &queue, const cv::Mat &image, std::chrono::milliseconds deadline)
{
    if (image.empty() || image.dims != 2 || image.type() != CV_8UC3)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a non-empty BGR uint8 image");
    if (deadline.count() < 0
        || deadline > std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::microseconds::max()))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid request deadline");

    std::lock_guard lock(queue.mutex);
    if (!queue.engine)
        throw Exception(Status::INVALID_OPERATION, "Image stream is closed");
    if (queue.preprocess.source_width || queue.preprocess.max_source_width)
        (void)resolvePreprocessGeometry(queue.preprocess, image.cols, image.rows);
    // All submissions use the same ordered source. Only the ready prefix can retire.
    auto &pending = queue.pending;
    while (!pending.empty() && pending.front().wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        pending.pop_front();
    if (pending.size() >= queue.limit)
        throw Exception(Status::NOT_READY, "Image stream reached max_inflight");

    RequestOptions options;
    options.deadline  = deadline;
    auto       handle = queue.engine->submit(image, std::move(options));
    const auto id     = handle.id();
    pending.push_back(std::move(handle).takeFuture().share());
    return {id, queue.engine, pending.back(), image.size()};
}

void drain(ImageQueue &queue)
{
    std::lock_guard lock(queue.mutex);
    if (!queue.engine)
        return;
    queue.engine->shutdown();
    queue.final_metrics = queue.engine->metrics();
    queue.pending.clear();
    queue.engine.reset();
}

EngineMetricsSnapshot snapshot(ImageQueue &queue)
{
    std::lock_guard lock(queue.mutex);
    return queue.engine ? queue.engine->metrics() : queue.final_metrics;
}

std::shared_ptr<ImageQueue> startImageQueue(std::shared_ptr<IExecutionPlan> plan, model::ModelRuntime runtime,
                                            const PreprocessSpec &spec, ImageStreamOptions options)
{
    if (!options.max_inflight || options.batch_size <= 0 || options.batch_wait.count() < 0
        || options.batch_wait
               > std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::microseconds::max()))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid image stream limits");

    EngineConfig config;
    config.model_name     = "image";
    config.runtime        = runtime;
    config.preprocess     = spec;
    config.max_batch_size = options.batch_size;
    config.max_wait       = options.batch_wait;
    config.queue_capacity = options.max_inflight;

    auto pipeline     = makeImagePipeline(spec, plan->inputs().front().desc.memory_kind);
    auto queue        = std::make_shared<ImageQueue>();
    queue->preprocess = spec;
    queue->limit      = options.max_inflight;
    queue->engine     = InferenceEngine::create(config, std::move(pipeline), std::move(plan));
    queue->engine->start();
    return queue;
}
} // namespace detail

namespace {
// The engine splits a batch before delivery. The task decoders expect a batch axis.
Shape singleShape(const InferenceResult &raw, const std::string &name)
{
    auto shape = raw.float_descriptors.at(name).shape;
    shape.dims.insert(shape.dims.begin(), 1);
    return shape;
}

std::vector<DetectionTensor> predictions(const InferenceResult &raw)
{
    std::vector<DetectionTensor> tensors;
    tensors.reserve(raw.outputs.size());
    for (const auto &[name, values] : raw.outputs) tensors.push_back({name, singleShape(raw, name), values});
    return tensors;
}
} // namespace

ImageStream<Classifications> openStream(const Classifier &task, ImageStreamOptions options, int top_k)
{
    if (top_k <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");
    std::vector<std::string> labels;
    auto                     src = ImageTaskSource::from(task, labels);
    return detail::ImageStreamFactory::start<Classifications>(
        std::move(src), options,
        [top_k, labels = std::move(labels)](const InferenceResult &raw, cv::Size)
        {
            if (raw.outputs.size() != 1)
                throw Exception(Status::INVALID_OPERATION, "Expected one classification output");
            const auto &[name, values] = *raw.outputs.begin();
            auto rows                  = decodeClassifications(values, singleShape(raw, name), top_k, labels);
            return std::move(rows.front());
        });
}

ImageStream<Detections> openStream(const Detector &task, ImageStreamOptions options)
{
    DetectionOptions settings;
    auto             src = ImageTaskSource::from(task, settings);
    return detail::ImageStreamFactory::start<Detections>(
        std::move(src), options,
        [settings = std::move(settings)](const InferenceResult &raw, cv::Size size)
        {
            auto rows = decodeDetections(predictions(raw), {&size, 1}, settings);
            return std::move(rows.front());
        });
}

ImageStream<Instances> openStream(const InstanceSegmenter &task, ImageStreamOptions options)
{
    DetectionOptions settings;
    float            threshold;
    auto             src = ImageTaskSource::from(task, settings, threshold);
    return detail::ImageStreamFactory::start<Instances>(
        std::move(src), options,
        [settings = std::move(settings), threshold](const InferenceResult &raw, cv::Size size)
        {
            auto rows = decodeInstances(predictions(raw), {&size, 1}, settings, threshold);
            return std::move(rows.front());
        });
}
} // namespace irt::engine
