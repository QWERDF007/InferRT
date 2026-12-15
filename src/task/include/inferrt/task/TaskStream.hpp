#pragma once

#include <inferrt/engine/ImageStream.hpp>
#include <inferrt/task/Export.h>
#include <inferrt/task/Task.hpp>

#include <chrono>
#include <memory>

namespace irt {

class TaskStream;

class INFERRT_TASK_API TaskRequest
{
public:
    uint64_t     id() const noexcept;
    bool         cancel() const;
    bool         done() const;
    bool         waitFor(std::chrono::milliseconds timeout) const;
    Task::Result result() const;

private:
    friend class TaskStream;
    struct State;
    explicit TaskRequest(std::shared_ptr<State> state) noexcept;
    std::shared_ptr<State> state_;
};

/// Bounded stream for detect -> crop -> encode -> ROI search with single continuation worker and ROI micro-batching.
class INFERRT_TASK_API TaskStream
{
public:
    explicit TaskStream(Task task, engine::ImageStreamOptions options = {});
    TaskStream(const TaskStream &)            = delete;
    TaskStream &operator=(const TaskStream &) = delete;
    TaskStream(TaskStream &&) noexcept;
    TaskStream &operator=(TaskStream &&) noexcept;
    ~TaskStream() noexcept;

    [[nodiscard]] TaskRequest                   submit(const cv::Mat &image, std::chrono::milliseconds deadline = {});
    [[nodiscard]] engine::EngineMetricsSnapshot metrics() const;
    [[nodiscard]] bool                          is_open() const noexcept;
    /// Idempotently closes the stream and waits for any concurrent closer; stops accepting new submissions,
    /// drains all accepted non-cancelled, non-expired requests through detection and retrieval, and joins the worker.
    void                                        close();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

namespace engine {
using irt::TaskRequest;
using irt::TaskStream;
} // namespace engine

} // namespace irt
