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
    request->source_sequence = source.next_submit++;
    ++source.active_count;
    active_requests_.emplace(request->id, request);
}

RequestPtr CompletionOrder::findActive(const uint64_t request_id) const
{
    std::lock_guard lock(mutex_);
    const auto      found = active_requests_.find(request_id);
    return found == active_requests_.end() ? nullptr : found->second;
}

bool CompletionOrder::cancel(const uint64_t request_id)
{
    std::vector<PendingCompletion> ready;
    {
        std::lock_guard lock(mutex_);
        const auto      found = active_requests_.find(request_id);
        if (found == active_requests_.end())
        {
            return false;
        }

        const RequestPtr request = found->second;
        if (!request || request->finished.load() || request->cancelled.exchange(true))
        {
            return false;
        }

        request->finished.store(true);
        active_requests_.erase(found);
        metrics_.recordRequestTerminal(FailureKind::Cancelled);
        auto [source_it, _] = sources_.try_emplace(request->source_id);
        auto &source        = source_it->second;
        if (source.active_count > 0)
        {
            --source.active_count;
        }
        PendingCompletion completion{request, false, {}, cancelledError()};
        if (request->preserve_source_order)
        {
            source.pending_completions.emplace(request->source_sequence, std::move(completion));
        }
        else
        {
            ready.push_back(std::move(completion));
            source.unordered_delivered.insert(request->source_sequence);
        }
        collectOrderedCompletionsLocked(ready, source_it);
        fulfill(std::move(ready));
        markIdleIfDrainedLocked(source_it);
    }
    return true;
}

void CompletionOrder::completeSuccess(const RequestPtr &request, InferenceResult result)
{
    if (!request)
    {
        return;
    }

    std::vector<PendingCompletion> ready;
    {
        std::lock_guard lock(mutex_);
        if (request->finished.exchange(true))
        {
            return;
        }
        result.request_id      = request->id;
        result.source_id       = request->source_id;
        result.source_sequence = request->source_sequence;
        active_requests_.erase(request->id);
        metrics_.recordRequestSuccess();
        auto [source_it, _] = sources_.try_emplace(request->source_id);
        auto &source        = source_it->second;
        if (source.active_count > 0)
        {
            --source.active_count;
        }
        PendingCompletion completion{request, true, std::move(result), nullptr};
        if (request->preserve_source_order)
        {
            source.pending_completions.emplace(request->source_sequence, std::move(completion));
        }
        else
        {
            ready.push_back(std::move(completion));
            source.unordered_delivered.insert(request->source_sequence);
        }
        collectOrderedCompletionsLocked(ready, source_it);
        fulfill(std::move(ready));
        markIdleIfDrainedLocked(source_it);
    }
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

    std::vector<PendingCompletion> ready;
    {
        std::lock_guard lock(mutex_);
        if (request->finished.exchange(true))
        {
            return;
        }
        active_requests_.erase(request->id);
        metrics_.recordRequestTerminal(kind);
        auto [source_it, _] = sources_.try_emplace(request->source_id);
        auto &source        = source_it->second;
        if (source.active_count > 0)
        {
            --source.active_count;
        }
        PendingCompletion completion{request, false, {}, std::move(resolved_error)};
        if (request->preserve_source_order)
        {
            source.pending_completions.emplace(request->source_sequence, std::move(completion));
        }
        else
        {
            ready.push_back(std::move(completion));
            source.unordered_delivered.insert(request->source_sequence);
        }
        collectOrderedCompletionsLocked(ready, source_it);
        fulfill(std::move(ready));
        markIdleIfDrainedLocked(source_it);
    }
}

void CompletionOrder::collectOrderedCompletionsLocked(std::vector<PendingCompletion> &ready,
                                                       const SourceMap::iterator       source_it)
{
    auto &source = source_it->second;
    for (;;)
    {
        const auto unordered_it = source.unordered_delivered.find(source.next_deliver);
        if (unordered_it != source.unordered_delivered.end())
        {
            source.unordered_delivered.erase(unordered_it);
            ++source.next_deliver;
            continue;
        }
        const auto pending_it = source.pending_completions.find(source.next_deliver);
        if (pending_it == source.pending_completions.end())
        {
            break;
        }
        ready.push_back(std::move(pending_it->second));
        source.pending_completions.erase(pending_it);
        ++source.next_deliver;
    }
}

void CompletionOrder::markIdleIfDrainedLocked(const SourceMap::iterator source_it)
{
    auto &source = source_it->second;
    if (source.active_count != 0 || !source.pending_completions.empty() || !source.unordered_delivered.empty())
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

void CompletionOrder::fulfill(std::vector<PendingCompletion> completions)
{
    for (auto &completion : completions)
    {
        if (!completion.request)
        {
            continue;
        }
        bool expected = false;
        if (!completion.request->fulfilled.compare_exchange_strong(expected, true))
        {
            continue;
        }
        try
        {
            if (completion.success)
            {
                completion.request->promise.set_value(std::move(completion.result));
            }
            else
            {
                completion.request->promise.set_exception(completion.error);
            }
        }
        catch (...)
        {
            metrics_.recordFault(FaultStage::CpuPostprocess, 0, completion.request, std::current_exception());
        }
    }
}

void CompletionOrder::shutdown()
{
    std::vector<PendingCompletion> remaining;
    {
        std::lock_guard lock(mutex_);
        std::map<std::string, std::map<uint64_t, PendingCompletion>> remaining_by_source;
        for (auto &[id, request] : active_requests_)
        {
            if (request && !request->finished.exchange(true))
            {
                metrics_.recordRequestTerminal(FailureKind::Failed);
                remaining_by_source[request->source_id].emplace(
                    request->source_sequence,
                    PendingCompletion{request, false, {},
                                       std::make_exception_ptr(
                                           irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine stopped"))});
            }
        }
        active_requests_.clear();
        for (auto &[source_id, source] : sources_)
        {
            for (auto &[sequence, completion] : source.pending_completions)
            {
                remaining_by_source[source_id].emplace(sequence, std::move(completion));
            }
        }
        sources_.clear();
        idle_sources_.clear();

        for (auto &[source_id, completions] : remaining_by_source)
        {
            for (auto &[sequence, completion] : completions)
            {
                remaining.push_back(std::move(completion));
            }
        }
        fulfill(std::move(remaining));
    }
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
