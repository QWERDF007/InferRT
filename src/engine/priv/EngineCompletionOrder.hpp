#pragma once

#include "EngineMetricsFault.hpp"

#include <inferrt/engine/Export.h>

#include <cstddef>
#include <exception>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace irt::engine::priv {

/** Owns active requests, source ordering, and exactly-once future delivery. */
class INFERRT_ENGINE_API CompletionOrder final
{
public:
    static constexpr size_t kDefaultMaxIdleSources = 1024;

    explicit CompletionOrder(EngineMetricsFault &metrics,
                             size_t              max_idle_sources = kDefaultMaxIdleSources) noexcept;

    void                     registerRequest(const RequestPtr &request);
    [[nodiscard]] RequestPtr findActive(uint64_t request_id) const;
    [[nodiscard]] bool       cancel(uint64_t request_id);

    void completeSuccess(const RequestPtr &request, InferenceResult result);
    void completeFailure(const RequestPtr &request, std::exception_ptr error, FailureKind kind);

    void                 shutdown();
    [[nodiscard]] size_t activeCount() const;
    [[nodiscard]] size_t trackedSourceCount() const;

private:
    struct SourceState
    {
        uint64_t                              next_submit{0};
        uint64_t                              next_deliver{0};
        size_t                                active_count{0};
        std::map<uint64_t, PendingCompletion> pending_completions;
        std::set<uint64_t>                    unordered_delivered;
        std::list<std::string>::iterator      idle_it{};
        bool                                  in_idle_list{false};
    };

    using SourceMap = std::unordered_map<std::string, SourceState>;

    void collectOrderedCompletionsLocked(std::vector<PendingCompletion> &ready, SourceMap::iterator source_it);
    void markIdleIfDrainedLocked(SourceMap::iterator source_it);
    void fulfill(std::vector<PendingCompletion> completions);

    EngineMetricsFault                      &metrics_;
    const size_t                             max_idle_sources_;
    mutable std::mutex                       mutex_;
    std::unordered_map<uint64_t, RequestPtr> active_requests_;
    SourceMap                                sources_;
    std::list<std::string>                   idle_sources_;
};

} // namespace irt::engine::priv
