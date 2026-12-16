#pragma once

#include <inferrt/core/Exception.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>

namespace irt::task::priv {

enum class CloseState : uint8_t
{
    Open    = 0,
    Closing = 1,
    Closed  = 2,
};

/// Coordinates single-closer shutdown with exception-safe wakeup of all concurrent waiters.
/// Uses a cached worker_id established under mutex before workerLoop can acquire it, so concurrent
/// callers never access std::thread while it is being joined.
template<class CloseUpstreamFn, class SignalStopFn, class JoinWorkerFn, class OnFinalizeLockedFn>
void coordinateSingleCloser(std::mutex &mutex, std::condition_variable &close_cv, CloseState &close_state,
                            std::atomic<bool> &open_flag, std::thread::id worker_id,
                            CloseUpstreamFn &&close_upstream, SignalStopFn &&signal_stop,
                            JoinWorkerFn &&join_worker, OnFinalizeLockedFn &&on_finalize_locked)
{
    const auto caller_id = std::this_thread::get_id();
    {
        std::unique_lock lock(mutex);
        if (close_state == CloseState::Closed)
            return;
        if (close_state == CloseState::Closing)
        {
            if (worker_id != std::thread::id{} && worker_id == caller_id)
                return;
            close_cv.wait(lock, [&] { return close_state == CloseState::Closed; });
            return;
        }
        if (worker_id != std::thread::id{} && worker_id == caller_id)
            throw Exception(Status::INVALID_OPERATION, "Cannot close TaskStream from its own worker thread");
        close_state = CloseState::Closing;
        open_flag.store(false, std::memory_order_release);
    }

    std::exception_ptr first_exception;
    struct FinalizeGuard
    {
        std::mutex              &mutex;
        std::condition_variable &close_cv;
        CloseState              &close_state;
        std::atomic<bool>       &open_flag;
        OnFinalizeLockedFn      &on_finalize_locked;

        ~FinalizeGuard() noexcept
        {
            {
                std::lock_guard lock(mutex);
                try
                {
                    on_finalize_locked();
                }
                catch (...)
                {
                }
                close_state = CloseState::Closed;
                open_flag.store(false, std::memory_order_release);
            }
            close_cv.notify_all();
        }
    } finalize_guard{mutex, close_cv, close_state, open_flag, on_finalize_locked};

    try
    {
        close_upstream();
    }
    catch (...)
    {
        first_exception = std::current_exception();
    }

    try
    {
        signal_stop();
    }
    catch (...)
    {
        if (!first_exception)
            first_exception = std::current_exception();
    }

    try
    {
        join_worker();
    }
    catch (...)
    {
        if (!first_exception)
            first_exception = std::current_exception();
    }

    if (first_exception)
        std::rethrow_exception(first_exception);
}

} // namespace irt::task::priv
