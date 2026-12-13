#include "EngineScheduler.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <string_view>
#include <tuple>
#include <inferrt/core/Exception.hpp>

namespace irt::engine::priv {

namespace {

std::chrono::steady_clock::time_point deadlineAfter(std::chrono::steady_clock::time_point start,
                                                   std::chrono::microseconds duration)
{
    constexpr auto limit = std::chrono::steady_clock::time_point::max();
    return duration > std::chrono::duration_cast<std::chrono::microseconds>(limit - start)
             ? limit : start + duration;
}

} // namespace

EngineScheduler::EngineScheduler(const EngineConfig &config, StateReader state_reader, StageQueue &prepare_queue,
                                 CompletionOrder &completions, EngineMetricsFault &metrics,
                                 const size_t max_inflight_batches)
    : config_(config)
    , state_reader_(std::move(state_reader))
    , prepare_queue_(prepare_queue)
    , completions_(completions)
    , metrics_(metrics)
    , max_inflight_batches_(max_inflight_batches)
{
    if (!state_reader_ || max_inflight_batches_ == 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "EngineScheduler requires a state reader and positive in-flight capacity");
    }
}

EngineScheduler::~EngineScheduler() noexcept
{
    stop();
}

EngineScheduler::SubmittedRequest EngineScheduler::submit(const cv::Mat &image, TensorInputMap inputs,
                                                           RequestOptions options)
{
    cv::Mat shallow(image);
    return submitInternal(std::move(shallow), false, std::move(inputs), std::move(options));
}

EngineScheduler::SubmittedRequest EngineScheduler::submit(cv::Mat &&image, TensorInputMap inputs,
                                                           RequestOptions options)
{
    return submitInternal(std::move(image), true, std::move(inputs), std::move(options));
}

EngineScheduler::SubmittedRequest EngineScheduler::submit(ExternalInputs inputs, RequestOptions options)
{
    return submitInternal({}, false, {}, std::move(options), std::move(inputs));
}

EngineScheduler::SubmittedRequest EngineScheduler::submitInternal(cv::Mat &&image, const bool allow_steal,
                                                                   TensorInputMap inputs, RequestOptions options, ExternalInputs external)
{
    if (image.empty() && external.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Input image is empty");
    }
    if (options.deadline.count() < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Request deadline must not be negative");
    }

    const auto submitted = std::chrono::steady_clock::now();
    auto request                   = std::make_shared<Request>();
    request->has_external_inputs   = !external.empty();
    request->external_inputs       = std::move(external);
    request->extra_inputs          = std::move(inputs);
    request->typed_inputs          = std::move(options.typed_inputs);
    request->submitted             = submitted;
    request->priority              = options.priority;
    request->source_id             = options.source_id.empty() ? "default" : std::move(options.source_id);
    request->preserve_source_order = options.preserve_source_order;
    if (!options.compatibility_key.empty())
    {
        request->compatibility_key = std::move(options.compatibility_key);
    }
    if (options.deadline.count() > 0)
    {
        request->deadline = deadlineAfter(request->submitted, options.deadline);
    }
    auto future = request->promise.get_future();

    RequestPtr dropped;
    std::unique_lock lock(mutex_);
    const auto running = [&] { return !stop_requested_ && state_reader_() == EngineState::Running; };
    const auto full = [&] { return requests_.size() + reservations_ >= config_.queue_capacity; };
    if (config_.queue_policy == QueuePolicy::Block || config_.queue_policy == QueuePolicy::DropOldest)
    {
        const auto available = [&] {
            return !running() || (config_.queue_policy == QueuePolicy::DropOldest
                                     ? reservations_ < config_.queue_capacity : !full());
        };
        if (request->deadline != std::chrono::steady_clock::time_point::max())
            space_condition_.wait_until(lock, request->deadline, available);
        else
            space_condition_.wait(lock, available);
    }
    const auto check_admission = [&] {
        if (!running())
            throw irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine is not accepting requests");
        if (std::chrono::steady_clock::now() >= request->deadline)
        {
            metrics_.recordRequestTerminal(FailureKind::TimedOut);
            std::rethrow_exception(timeoutError());
        }
    };
    check_admission();
    if (full() && config_.queue_policy == QueuePolicy::Reject)
    {
        metrics_.recordRequestRejected();
        throw irt::Exception(irt::Status::NOT_READY, "Inference request queue is full");
    }
    if (full() && config_.queue_policy == QueuePolicy::DropNewest)
    {
        request->id = next_request_id_++;
        request->preserve_source_order = false;
        completions_.registerRequest(request);
        lock.unlock();
        request->releaseQueuedInputs();
        completions_.completeFailure(request, droppedError(), FailureKind::Dropped);
        return {request->id, std::move(future)};
    }

    const bool transfer = allow_steal && image.u && CV_XADD(&image.u->refcount, 0) == 1 && !image.isSubmatrix();
    if (!transfer && !request->has_external_inputs)
    {
        ++reservations_;
        lock.unlock();
        try
        {
            request->image = image.clone();
        }
        catch (...)
        {
            lock.lock();
            --reservations_;
            space_condition_.notify_all();
            throw;
        }
        lock.lock();
        --reservations_;
        space_condition_.notify_all();
        check_admission();
    }
    request->id = next_request_id_++;
    requests_.push_back(request);
    try
    {
        completions_.registerRequest(request);
    }
    catch (...)
    {
        requests_.pop_back();
        throw;
    }
    if (transfer) request->image = std::move(image);
    if (requests_.size() > config_.queue_capacity)
    {
        dropped = std::move(requests_.front());
        requests_.pop_front();
    }
    metrics_.recordRequestAccepted(requests_.size());
    lock.unlock();
    request_condition_.notify_one();
    if (dropped)
    {
        dropped->releaseQueuedInputs();
        completions_.completeFailure(dropped, droppedError(), FailureKind::Dropped);
    }
    return {request->id, std::move(future)};
}

bool EngineScheduler::cancel(const uint64_t request_id)
{
    // Same lock order as registration. A waiter awakened by cancellation
    // cannot enter admission until the cancelled frame has left the queue.
    std::unique_lock lock(mutex_);
    if (!completions_.cancel(request_id))
        return false;
    const auto it = std::ranges::find_if(requests_, [request_id](const auto &r) { return r->id == request_id; });
    if (it == requests_.end())
        return true; // Already dispatched. Its executor still owns the inputs.
    auto removed = std::move(*it);
    requests_.erase(it);
    metrics_.recordRequestQueueSize(requests_.size());
    lock.unlock();
    space_condition_.notify_all();
    request_condition_.notify_one();
    metrics_.recordFault(FaultStage::Scheduler, -1, removed, cancelledError(), false);
    removed->releaseQueuedInputs();
    return true;
}

void EngineScheduler::start()
{
    std::lock_guard lock(mutex_);
    if (started_)
    {
        return;
    }
    stop_requested_ = false;
    started_        = true;
    worker_         = std::thread([this] { run(); });
}

void EngineScheduler::stop() noexcept
{
    {
        std::lock_guard lock(mutex_);
        stop_requested_ = true;
    }
    request_condition_.notify_all();
    space_condition_.notify_all();
    if (worker_.joinable() && worker_.get_id() != std::this_thread::get_id())
    {
        worker_.join();
    }
}

void EngineScheduler::notifyStateChanged() noexcept
{
    std::lock_guard lock(mutex_);
    request_condition_.notify_all();
    space_condition_.notify_all();
}

void EngineScheduler::notifyBatchFinished() noexcept
{
    std::lock_guard lock(mutex_);
    request_condition_.notify_one();
}

size_t EngineScheduler::pendingRequests() const
{
    std::lock_guard lock(mutex_);
    return requests_.size();
}

EngineScheduler::Snapshot EngineScheduler::snapshot() const
{
    std::lock_guard lock(mutex_);
    return {requests_.size(), worker_.joinable()};
}

std::chrono::steady_clock::time_point EngineScheduler::pruneQueuedRequestsLocked(
    std::vector<std::pair<RequestPtr, FailureKind>> &finished)
{
    const auto now = std::chrono::steady_clock::now();
    auto next_expiry = std::chrono::steady_clock::time_point::max();
    for (auto it = requests_.begin(); it != requests_.end();)
    {
        if ((*it)->deadline <= now)
        {
            finished.emplace_back(std::move(*it), FailureKind::TimedOut);
            it = requests_.erase(it);
        }
        else
        {
            next_expiry = std::min(next_expiry, (*it)->deadline);
            ++it;
        }
    }
    if (!finished.empty())
    {
        metrics_.recordRequestQueueSize(requests_.size());
    }
    return next_expiry;
}

EngineScheduler::BatchGroupSelection EngineScheduler::selectBatchGroupLocked(
    const size_t target, const bool draining, const std::chrono::steady_clock::time_point now) const
{
    struct GroupStats
    {
        RequestPtr                            seed;
        size_t                                count{0};
        std::chrono::steady_clock::time_point deadline{std::chrono::steady_clock::time_point::max()};
    };

    std::map<std::pair<int, std::string_view>, GroupStats> groups;
    for (const auto &request : requests_)
    {
        const auto request_deadline = std::min(deadlineAfter(request->submitted, config_.max_wait), request->deadline);
        auto &group = groups[{request->priority, request->compatibility_key}];
        ++group.count;
        if (!group.seed || request->submitted < group.seed->submitted) group.seed = request;
        group.deadline = std::min(group.deadline, request_deadline);
    }

    BatchGroupSelection selection;
    for (const auto &[key, group] : groups)
    {
        selection.earliest_deadline = std::min(selection.earliest_deadline, group.deadline);
        const bool group_ready      = draining || group.count >= target || now >= group.deadline;
        if (!group_ready)
        {
            continue;
        }
        if (!selection.ready || group.seed->priority > selection.seed->priority
            || (group.seed->priority == selection.seed->priority
                && std::tie(group.seed->submitted, group.seed->id) < std::tie(selection.seed->submitted, selection.seed->id)))
        {
            selection.ready            = true;
            selection.seed             = group.seed;
            selection.compatible_count = group.count;
        }
    }
    return selection;
}

size_t EngineScheduler::preferredBatchSize(const size_t compatible_count) const
{
    const size_t maximum = std::min(compatible_count, static_cast<size_t>(config_.max_batch_size));
    if (config_.preferred_batch_sizes.empty())
    {
        return maximum;
    }
    size_t preferred = 0;
    for (const int size : config_.preferred_batch_sizes)
    {
        if (size <= static_cast<int>(maximum))
        {
            preferred = std::max(preferred, static_cast<size_t>(size));
        }
    }
    return preferred == 0 ? maximum : preferred;
}

std::vector<RequestPtr> EngineScheduler::takeCompatibleBatchLocked(const Request &seed, const size_t count)
{
    std::vector<RequestPtr> batch;
    batch.reserve(count);
    for (auto it = requests_.begin(); it != requests_.end() && batch.size() < count;)
    {
        if ((*it)->priority == seed.priority && (*it)->compatibility_key == seed.compatibility_key)
        {
            batch.push_back(std::move(*it));
            it = requests_.erase(it);
        }
        else
        {
            ++it;
        }
    }
    metrics_.recordRequestQueueSize(requests_.size());
    return batch;
}

void EngineScheduler::failQueuedRequests(const std::vector<std::pair<RequestPtr, FailureKind>> &requests)
{
    for (const auto &[request, kind] : requests)
    {
        std::exception_ptr error;
        bool              fatal = false;
        switch (kind)
        {
        case FailureKind::Cancelled:
            error = cancelledError();
            break;
        case FailureKind::TimedOut:
            error = timeoutError();
            break;
        case FailureKind::Dropped:
            error = droppedError();
            break;
        case FailureKind::Failed:
            error = failedError();
            fatal = true;
            break;
        }
        metrics_.recordFault(FaultStage::Scheduler, -1, request, error, fatal);
        request->releaseQueuedInputs();
        completions_.completeFailure(request, error, kind);
    }
}

void EngineScheduler::run()
{
    for (;;)
    {
        std::vector<std::pair<RequestPtr, FailureKind>> finished;
        BatchPtr                                        batch;
        bool                                            notify_space = false;
        bool                                            exit         = false;
        {
            std::unique_lock lock(mutex_);
            for (;;)
            {
                const auto next_expiry = pruneQueuedRequestsLocked(finished);
                if (!finished.empty())
                {
                    notify_space = true;
                    break;
                }

                const auto state = state_reader_();
                if (state == EngineState::Failed)
                {
                    for (auto &request : requests_)
                    {
                        finished.emplace_back(std::move(request), FailureKind::Failed);
                    }
                    requests_.clear();
                    metrics_.recordRequestQueueSize(0);
                    notify_space = true;
                    exit = true;
                    break;
                }
                if (requests_.empty())
                {
                    if (stop_requested_ || state == EngineState::Failed || state == EngineState::Draining
                        || state == EngineState::Stopped)
                    {
                        exit = true;
                        break;
                    }
                    request_condition_.wait(lock, [this]
                                            {
                                                const auto state = state_reader_();
                                                return !requests_.empty() || stop_requested_ || state == EngineState::Failed
                                                    || state == EngineState::Draining || state == EngineState::Stopped;
                                            });
                    continue;
                }
                if (metrics_.inflightBatches() >= max_inflight_batches_)
                {
                    // Expiry must be processed even if no slot finishes.
                    if (next_expiry == std::chrono::steady_clock::time_point::max())
                        request_condition_.wait(lock);
                    else
                        request_condition_.wait_until(lock, next_expiry);
                    continue;
                }

                const size_t target = config_.preferred_batch_sizes.empty()
                                        ? static_cast<size_t>(config_.max_batch_size)
                                        : static_cast<size_t>(*std::max_element(
                                              config_.preferred_batch_sizes.begin(),
                                              config_.preferred_batch_sizes.end()));
                const bool draining  = state == EngineState::Draining || stop_requested_;
                const auto now       = std::chrono::steady_clock::now();
                const auto selection = selectBatchGroupLocked(target, draining, now);
                if (!selection.ready)
                {
                    request_condition_.wait_until(lock, selection.earliest_deadline);
                    continue;
                }

                const size_t count = draining
                                       ? std::min(selection.compatible_count, static_cast<size_t>(config_.max_batch_size))
                                       : preferredBatchSize(selection.compatible_count);
                batch = std::make_shared<BatchState>();
                batch->requests  = takeCompatibleBatchLocked(*selection.seed, count);
                batch->scheduled = std::chrono::steady_clock::now();
                if (!metrics_.tryStartBatch(max_inflight_batches_))
                {
                    for (auto it = batch->requests.rbegin(); it != batch->requests.rend(); ++it)
                    {
                        requests_.push_front(std::move(*it));
                    }
                    batch.reset();
                    continue;
                }
                notify_space = true;
                break;
            }
        }

        if (notify_space)
        {
            space_condition_.notify_all();
        }
        if (!finished.empty())
        {
            failQueuedRequests(finished);
        }
        if (exit)
        {
            return;
        }
        if (!batch)
        {
            continue;
        }
        if (!prepare_queue_.push(batch))
        {
            std::vector<std::pair<RequestPtr, FailureKind>> failed;
            for (const auto &request : batch->requests)
            {
                failed.emplace_back(request, FailureKind::Failed);
            }
            failQueuedRequests(failed);
            (void)metrics_.finishBatch(batch);
        }
    }
}

} // namespace irt::engine::priv
