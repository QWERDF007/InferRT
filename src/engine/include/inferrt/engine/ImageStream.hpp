#pragma once

#include <inferrt/engine/InferenceEngine.hpp>
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/InstanceSegmenter.hpp>

#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <utility>

namespace irt::engine {

struct ImageStreamOptions
{
    size_t                    max_inflight{8};
    int                       batch_size{1};
    std::chrono::milliseconds batch_wait{0};
};

namespace detail {
class ImageQueue;

struct ImageTicket
{
    uint64_t                            id;
    std::weak_ptr<InferenceEngine>      engine;
    std::shared_future<InferenceResult> future;
    cv::Size                            size;
};

INFERRT_ENGINE_API ImageTicket           enqueue(ImageQueue &, const cv::Mat &, std::chrono::milliseconds);
INFERRT_ENGINE_API void                  drain(ImageQueue &);
INFERRT_ENGINE_API EngineMetricsSnapshot snapshot(ImageQueue &);
struct ImageStreamFactory;
} // namespace detail

template<class Result>
class ImageStream;

/// Each read decodes a fresh result. A request does not keep its stream or model alive.
template<class Result>
class ImageRequest
{
public:
    uint64_t id() const noexcept
    {
        return ticket_.id;
    }

    bool cancel() const
    {
        auto engine = ticket_.engine.lock();
        return engine && engine->cancel(id());
    }

    bool done() const
    {
        return waitFor(std::chrono::milliseconds::zero());
    }

    bool waitFor(std::chrono::milliseconds timeout) const
    {
        return ticket_.future.wait_for(timeout) == std::future_status::ready;
    }

    Result result() const
    {
        return (*decode_)(ticket_.future.get(), ticket_.size);
    }

private:
    friend class ImageStream<Result>;
    using Decoder = std::function<Result(const InferenceResult &, cv::Size)>;

    ImageRequest(detail::ImageTicket ticket, std::shared_ptr<const Decoder> decode)
        : ticket_(std::move(ticket))
        , decode_(std::move(decode))
    {
    }

    detail::ImageTicket            ticket_;
    std::shared_ptr<const Decoder> decode_;
};

/// A bounded stream of BGR snapshots. Closing drains accepted work and rejects new frames.
template<class Result>
class ImageStream
{
public:
    ImageStream(ImageStream &&) noexcept            = default;
    ImageStream &operator=(ImageStream &&) noexcept = default;

    [[nodiscard]] ImageRequest<Result> submit(const cv::Mat &image, std::chrono::milliseconds deadline = {})
    {
        return {detail::enqueue(*queue_, image, deadline), decode_};
    }

    [[nodiscard]] EngineMetricsSnapshot metrics() const
    {
        return detail::snapshot(*queue_);
    }

    void close()
    {
        detail::drain(*queue_);
    }

private:
    friend struct detail::ImageStreamFactory;
    using Decoder = typename ImageRequest<Result>::Decoder;

    ImageStream(std::shared_ptr<detail::ImageQueue> queue, Decoder decode)
        : queue_(std::move(queue))
        , decode_(std::make_shared<const Decoder>(std::move(decode)))
    {
    }

    std::shared_ptr<detail::ImageQueue> queue_;
    std::shared_ptr<const Decoder>      decode_;
};

namespace detail {
INFERRT_ENGINE_API std::shared_ptr<ImageQueue> startImageQueue(std::shared_ptr<IExecutionPlan> plan,
                                                              model::ModelRuntime runtime, const PreprocessSpec &spec,
                                                              ImageStreamOptions options);

struct ImageStreamFactory
{
    template<class Result, class Source, class Decode>
    static ImageStream<Result> start(Source src, ImageStreamOptions options, Decode decode)
    {
        auto queue = startImageQueue(std::move(src.plan), src.runtime, src.preprocess, options);
        return {std::move(queue), std::move(decode)};
    }
};
} // namespace detail

INFERRT_ENGINE_API ImageStream<Classifications> openStream(const Classifier &, ImageStreamOptions options = {},
                                                           int top_k = 1);
INFERRT_ENGINE_API ImageStream<Detections> openStream(const Detector &, ImageStreamOptions options = {});
INFERRT_ENGINE_API ImageStream<Instances> openStream(const InstanceSegmenter &, ImageStreamOptions options = {});

} // namespace irt::engine
