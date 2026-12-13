#include "EngineCompletionOrder.hpp"

#include <inferrt/core/Exception.hpp>

#include <iterator>

namespace irt::engine::priv {

CompletionOrder::CompletionOrder(EngineMetricsFault &metrics, const size_t max_idle_sources) noexcept
    : metrics_(metrics)
    , max_idle_sources_(max_idle_sources)
{
}

void CompletionOrder::registerRequest(const RequestPtr &request)
{
    if (!request)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Cannot register an empty inference request");
    }
    if (request->source_id.empty())
    {
        request->source_id = "default";
    }

    std::lock_guard lock(mutex_);
    if (active_requests_.contains(request->id))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "Inference request id is already registered: %llu",
                             static_cast<unsigned long long>(request->id));
    }

    auto &source = sources_[request->source_id];
    if (source.in_idle_list)
    {
        idle_sources_.erase(source.idle_it);
        source.in_idle_list = false;
    }
    request->source_sequence = source.next_submit;
    source.outstanding.try_emplace(source.next_submit);
    try
    {
        active_requests_.emplace(request->id, request);
    }
    catch (...)
    {
        source.outstanding.erase(source.next_submit);
        markIdleIfDrainedLocked(sources_.find(request->source_id));
        throw;
    }
    ++source.next_submit;
}

RequestPtr CompletionOrder::findActive(const uint64_t request_id) const
{
    std::lock_guard lock(mutex_);
    const auto      found = active_requests_.find(request_id);
    return found == active_requests_.end() ? nullptr : found->second;
}

bool CompletionOrder::cancel(const uint64_t request_id)
{
    std::lock_guard lock(mutex_);
    const auto found = active_requests_.find(request_id);
    if (found == active_requests_.end())
        return false;

    const RequestPtr request = found->second;
    request->cancelled.store(true);
    metrics_.recordRequestTerminal(FailureKind::Cancelled);
    finishLocked(request, std::nullopt, cancelledError());
    return true;
}

void CompletionOrder::completeSuccess(const RequestPtr &request, InferenceResult result)
{
    if (!request)
        return;
    std::lock_guard lock(mutex_);
    const auto found = active_requests_.find(request->id);
    if (found == active_requests_.end() || found->second != request)
        return;

    result.request_id      = request->id;
    result.source_id       = request->source_id;
    result.source_sequence = request->source_sequence;
    finishLocked(request, std::move(result), nullptr);
}

void CompletionOrder::completeFailure(const RequestPtr &request, const std::exception_ptr error,
                                      const FailureKind kind)
{
    if (!request)
    {
        return;
    }

    std::exception_ptr resolved_error = error;
    if (!resolved_error)
    {
        switch (kind)
        {
        case FailureKind::Failed:
            resolved_error = failedError();
            break;
        case FailureKind::Cancelled:
            resolved_error = cancelledError();
            break;
        case FailureKind::TimedOut:
            resolved_error = timeoutError();
            break;
        case FailureKind::Dropped:
            resolved_error = droppedError();
            break;
        }
    }

    std::lock_guard lock(mutex_);
    const auto found = active_requests_.find(request->id);
    if (found == active_requests_.end() || found->second != request)
        return;
    metrics_.recordRequestTerminal(kind);
    finishLocked(request, std::nullopt, std::move(resolved_error));
}

void CompletionOrder::finishLocked(const RequestPtr &request, std::optional<InferenceResult> result,
                                   std::exception_ptr error)
{
    auto source = sources_.find(request->source_id);
    auto &outstanding = source->second.outstanding;
    auto slot = outstanding.find(request->source_sequence);
    PendingCompletion completion{std::move(request->promise), request->deadline, std::move(result), std::move(error)};
    active_requests_.erase(request->id);
    if (request->preserve_source_order && slot != outstanding.begin())
    {
        slot->second = std::make_unique<PendingCompletion>(std::move(completion));
        return;
    }
    outstanding.erase(slot);
    fulfill(completion);
    while (!outstanding.empty() && outstanding.begin()->second)
    {
        fulfill(*outstanding.begin()->second);
        outstanding.erase(outstanding.begin());
    }
    markIdleIfDrainedLocked(source);
}

void CompletionOrder::markIdleIfDrainedLocked(const SourceMap::iterator source_it)
{
    auto &source = source_it->second;
    if (!source.outstanding.empty())
    {
        return;
    }
    if (max_idle_sources_ == 0)
    {
        sources_.erase(source_it);
        return;
    }
    if (source.in_idle_list)
    {
        idle_sources_.erase(source.idle_it);
    }
    idle_sources_.push_back(source_it->first);
    source.idle_it      = std::prev(idle_sources_.end());
    source.in_idle_list = true;
    while (idle_sources_.size() > max_idle_sources_)
    {
        sources_.erase(idle_sources_.front());
        idle_sources_.pop_front();
    }
}

void CompletionOrder::fulfill(PendingCompletion &completion)
{
    try
    {
        if (completion.error)
            completion.promise.set_exception(completion.error);
        else if (completion.deadline <= std::chrono::steady_clock::now())
        {
            metrics_.recordRequestTerminal(FailureKind::TimedOut);
            completion.promise.set_exception(timeoutError());
        }
        else
        {
            metrics_.recordRequestSuccess();
            completion.promise.set_value(std::move(*completion.result));
        }
    }
    catch (...)
    {
        metrics_.recordFault(FaultStage::CpuPostprocess, 0, nullptr, std::current_exception());
    }
}

void CompletionOrder::shutdown()
{
    std::lock_guard lock(mutex_);
    const auto stopped = std::make_exception_ptr(
        irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine stopped"));
    while (!active_requests_.empty())
    {
        const RequestPtr request = active_requests_.begin()->second;
        metrics_.recordRequestTerminal(FailureKind::Failed);
        finishLocked(request, std::nullopt, stopped);
    }
    sources_.clear();
    idle_sources_.clear();
}

size_t CompletionOrder::activeCount() const
{
    std::lock_guard lock(mutex_);
    return active_requests_.size();
}

size_t CompletionOrder::trackedSourceCount() const
{
    std::lock_guard lock(mutex_);
    return sources_.size();
}

} // namespace irt::engine::priv
