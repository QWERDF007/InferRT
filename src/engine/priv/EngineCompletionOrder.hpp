#pragma once

#include "EngineMetricsFault.hpp"

#include <inferrt/engine/Export.h>

#include <cstddef>
#include <exception>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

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
    struct PendingCompletion
    {
        std::promise<InferenceResult>          promise;
        std::chrono::steady_clock::time_point deadline;
        std::optional<InferenceResult>        result;
        std::exception_ptr                    error;
    };

    struct SourceState
    {
        uint64_t next_submit{0};
        // Only undelivered sequences exist. A null entry is still executing.
        std::map<uint64_t, std::unique_ptr<PendingCompletion>> outstanding;
        std::list<std::string>::iterator idle_it{};
        bool in_idle_list{false};
    };

    using SourceMap = std::unordered_map<std::string, SourceState>;

    void finishLocked(const RequestPtr &request, std::optional<InferenceResult> result, std::exception_ptr error);
    void markIdleIfDrainedLocked(SourceMap::iterator source_it);
    void fulfill(PendingCompletion &completion);

    EngineMetricsFault                      &metrics_;
    const size_t                             max_idle_sources_;
    mutable std::mutex                       mutex_;
    std::unordered_map<uint64_t, RequestPtr> active_requests_;
    SourceMap                                sources_;
    std::list<std::string>                   idle_sources_;
};

} // namespace irt::engine::priv
