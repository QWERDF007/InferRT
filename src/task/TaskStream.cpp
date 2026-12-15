#include <inferrt/task/TaskStream.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace irt {

namespace {
enum class RequestLifecycle : uint8_t
{
    Active    = 0,
    Cancelled = 1,
    Completed = 2,
};

enum class CloseState : uint8_t
{
    Open    = 0,
    Closing = 1,
    Closed  = 2,
};
} // namespace

struct TaskRequest::State
{
    engine::ImageRequest<Detections>      detection;
    std::shared_future<Task::Result>      future;
    std::shared_ptr<std::atomic<uint8_t>> lifecycle;

    State(engine::ImageRequest<Detections> det, std::shared_future<Task::Result> fut,
          std::shared_ptr<std::atomic<uint8_t>> req_lifecycle)
        : detection(std::move(det))
        , future(std::move(fut))
        , lifecycle(std::move(req_lifecycle))
    {
    }
};

TaskRequest::TaskRequest(std::shared_ptr<State> state) noexcept
    : state_(std::move(state))
{
}

uint64_t TaskRequest::id() const noexcept
{
    return state_->detection.id();
}

bool TaskRequest::cancel() const
{
    uint8_t expected = static_cast<uint8_t>(RequestLifecycle::Active);
    if (!state_->lifecycle->compare_exchange_strong(
            expected, static_cast<uint8_t>(RequestLifecycle::Cancelled), std::memory_order_acq_rel))
    {
        return false;
    }
    (void)state_->detection.cancel();
    return true;
}

bool TaskRequest::done() const
{
    return waitFor(std::chrono::milliseconds::zero());
}

bool TaskRequest::waitFor(std::chrono::milliseconds timeout) const
{
    return state_->future.wait_for(timeout) == std::future_status::ready;
}

Task::Result TaskRequest::result() const
{
    return state_->future.get();
}

class TaskStream::Impl
{
public:
    struct WorkItem
    {
        std::shared_ptr<const cv::Mat>                  frame;
        std::optional<engine::ImageRequest<Detections>> detection;
        std::shared_ptr<std::atomic<uint8_t>>           lifecycle;
        search::RoiGallery::Snapshot                    snapshot;
        std::chrono::steady_clock::time_point           start;
        std::chrono::milliseconds                       deadline;
        std::promise<Task::Result>                      promise;
    };

    Impl(Task t, engine::ImageStreamOptions options)
        : task(std::move(t))
        , limit(options.max_inflight)
        , max_batch(static_cast<size_t>(std::max(1, options.batch_size)))
        , stream(engine::openStream(task.detector(), options))
    {
        worker = std::thread([this] { workerLoop(); });
    }

    ~Impl() noexcept
    {
        close();
    }

    TaskRequest submit(const cv::Mat &image, std::chrono::milliseconds deadline)
    {
        if (image.empty() || image.dims != 2 || image.type() != CV_8UC3)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a non-empty BGR uint8 image");
        if (deadline.count() < 0
            || deadline > std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::microseconds::max()))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid task deadline");

        search::RoiGallery::Snapshot snapshot;
        {
            std::lock_guard lock(mutex);
            if (close_state != CloseState::Open)
                throw Exception(Status::INVALID_OPERATION, "Task stream is closed");
            std::erase_if(inflight, [](const TaskRequest &r) { return r.done(); });
            if (inflight.size() + reserved_inflight >= limit)
                throw Exception(Status::NOT_READY, "Task stream reached max_inflight");
            ++reserved_inflight;
            snapshot = task.gallerySnapshot();
        }
        struct ReserveGuard
        {
            Impl *self;
            bool  active{true};
            ~ReserveGuard()
            {
                if (active)
                {
                    std::lock_guard lock(self->mutex);
                    --self->reserved_inflight;
                }
            }
        } guard{this};

        auto frame     = std::make_shared<const cv::Mat>(image.clone());
        auto lifecycle = std::make_shared<std::atomic<uint8_t>>(static_cast<uint8_t>(RequestLifecycle::Active));
        auto work      = std::make_shared<WorkItem>();
        work->frame     = std::move(frame);
        work->lifecycle = lifecycle;
        work->snapshot  = std::move(snapshot);
        work->start     = std::chrono::steady_clock::now();
        work->deadline  = deadline;
        auto future     = work->promise.get_future().share();

        std::lock_guard lock(mutex);
        if (close_state != CloseState::Open)
            throw Exception(Status::INVALID_OPERATION, "Task stream is closed");

        auto detection = stream.submit(*work->frame, deadline);
        work->detection.emplace(detection);
        auto request = TaskRequest(
            std::make_shared<TaskRequest::State>(std::move(detection), std::move(future), std::move(lifecycle)));
        work_queue.push_back(std::move(work));
        inflight.push_back(request);
        --reserved_inflight;
        guard.active = false;
        cv.notify_one();
        return request;
    }

    engine::EngineMetricsSnapshot metrics() const
    {
        return stream.metrics();
    }

    bool isOpen() const noexcept
    {
        return open_.load(std::memory_order_acquire);
    }

    void close()
    {
        {
            std::unique_lock lock(mutex);
            if (close_state == CloseState::Closed)
                return;
            if (close_state == CloseState::Closing)
            {
                if (worker.get_id() == std::this_thread::get_id())
                    return;
                close_cv.wait(lock, [this] { return close_state == CloseState::Closed; });
                return;
            }
            if (worker.get_id() == std::this_thread::get_id())
                throw Exception(Status::INVALID_OPERATION, "Cannot close TaskStream from its own worker thread");
            close_state = CloseState::Closing;
            open_.store(false, std::memory_order_release);
        }
        stream.close();
        {
            std::lock_guard lock(mutex);
            stop_requested = true;
        }
        cv.notify_all();
        if (worker.joinable())
            worker.join();
        {
            std::lock_guard lock(mutex);
            inflight.clear();
            close_state = CloseState::Closed;
        }
        close_cv.notify_all();
    }

private:
    static bool isCancelled(const WorkItem &item) noexcept
    {
        return item.lifecycle->load(std::memory_order_acquire) == static_cast<uint8_t>(RequestLifecycle::Cancelled);
    }

    static bool isExpired(const WorkItem &item) noexcept
    {
        return item.deadline.count() > 0 && std::chrono::steady_clock::now() - item.start >= item.deadline;
    }

    static void failItem(WorkItem &item, std::exception_ptr ex) noexcept
    {
        uint8_t expected = static_cast<uint8_t>(RequestLifecycle::Active);
        (void)item.lifecycle->compare_exchange_strong(
            expected, static_cast<uint8_t>(RequestLifecycle::Completed), std::memory_order_acq_rel);
        if (expected == static_cast<uint8_t>(RequestLifecycle::Cancelled))
        {
            try
            {
                item.promise.set_exception(
                    std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
            }
            catch (...)
            {
            }
            return;
        }
        try
        {
            item.promise.set_exception(std::move(ex));
        }
        catch (...)
        {
        }
    }

    static void completeValue(WorkItem &item, Task::Result &&value) noexcept
    {
        uint8_t expected = static_cast<uint8_t>(RequestLifecycle::Active);
        if (item.lifecycle->compare_exchange_strong(
                expected, static_cast<uint8_t>(RequestLifecycle::Completed), std::memory_order_acq_rel))
        {
            try
            {
                item.promise.set_value(std::move(value));
            }
            catch (...)
            {
            }
            return;
        }
        failItem(item, std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
    }

    void processSingleFallback(const std::shared_ptr<WorkItem> &item, Detections &&dets)
    {
        if (isCancelled(*item))
        {
            failItem(*item, std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
            return;
        }
        if (isExpired(*item))
        {
            failItem(*item, std::make_exception_ptr(Exception(Status::NOT_READY, "Task deadline expired")));
            return;
        }
        try
        {
            std::vector<Detections> single_det;
            single_det.push_back(std::move(dets));
            auto rows = task.retrieve({item->frame.get(), 1}, std::move(single_det), item->snapshot);
            if (isCancelled(*item))
            {
                failItem(*item, std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
                return;
            }
            if (isExpired(*item))
            {
                failItem(*item, std::make_exception_ptr(Exception(Status::NOT_READY, "Task deadline expired")));
                return;
            }
            completeValue(*item, std::move(rows.front()));
        }
        catch (...)
        {
            failItem(*item, std::current_exception());
        }
    }

    void workerLoop()
    {
        while (true)
        {
            std::shared_ptr<WorkItem> head;
            {
                std::unique_lock lock(mutex);
                cv.wait(lock, [this] { return !work_queue.empty() || stop_requested; });
                if (work_queue.empty())
                {
                    if (stop_requested)
                        break;
                    continue;
                }
                head = std::move(work_queue.front());
                work_queue.pop_front();
            }

            std::vector<std::shared_ptr<WorkItem>> items;
            items.push_back(std::move(head));

            struct ReadyItem
            {
                std::shared_ptr<WorkItem> item;
                Detections                detections;
            };
            std::vector<ReadyItem> ready;

            // Wait for the head detection outside lock so new submissions are never blocked.
            auto collect = [&](const std::shared_ptr<WorkItem> &item)
            {
                try
                {
                    auto dets = item->detection->result();
                    if (isCancelled(*item))
                    {
                        failItem(*item, std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
                        return;
                    }
                    if (isExpired(*item))
                    {
                        failItem(*item, std::make_exception_ptr(Exception(Status::NOT_READY, "Task deadline expired")));
                        return;
                    }
                    ready.push_back({item, std::move(dets)});
                }
                catch (...)
                {
                    failItem(*item, std::current_exception());
                }
            };

            collect(items.front());

            // Coalesce additional already-completed detections up to max_batch for ROI micro-batching.
            if (max_batch > 1)
            {
                std::vector<std::shared_ptr<WorkItem>> extra;
                {
                    std::lock_guard lock(mutex);
                    while (extra.size() + 1 < max_batch && !work_queue.empty()
                           && work_queue.front()->snapshot.generationId() == items.front()->snapshot.generationId()
                           && work_queue.front()->detection->done())
                    {
                        extra.push_back(std::move(work_queue.front()));
                        work_queue.pop_front();
                    }
                }
                for (auto &item : extra)
                    collect(item);
            }

            if (ready.empty())
                continue;

            if (ready.size() == 1)
            {
                processSingleFallback(ready[0].item, std::move(ready[0].detections));
                continue;
            }

            std::vector<cv::Mat>    frames;
            std::vector<Detections> dets;
            frames.reserve(ready.size());
            dets.reserve(ready.size());
            for (const auto &entry : ready)
            {
                frames.push_back(*entry.item->frame);
                dets.push_back(entry.detections);
            }

            try
            {
                auto rows = task.retrieve(frames, std::move(dets), ready.front().item->snapshot);
                for (size_t i = 0; i < ready.size(); ++i)
                {
                    auto &item = *ready[i].item;
                    if (isCancelled(item))
                    {
                        failItem(item, std::make_exception_ptr(Exception(Status::INVALID_OPERATION, "Task cancelled")));
                        continue;
                    }
                    if (isExpired(item))
                    {
                        failItem(item, std::make_exception_ptr(Exception(Status::NOT_READY, "Task deadline expired")));
                        continue;
                    }
                    completeValue(item, std::move(rows[i]));
                }
            }
            catch (...)
            {
                // Isolate per-frame failures instead of failing valid sibling items in the micro-batch.
                for (auto &entry : ready)
                    processSingleFallback(entry.item, std::move(entry.detections));
            }
        }
    }

    Task                                  task;
    size_t                                limit;
    size_t                                max_batch;
    engine::ImageStream<Detections>       stream;
    mutable std::mutex                    mutex;
    std::condition_variable               cv;
    std::condition_variable               close_cv;
    std::atomic<bool>                     open_{true};
    CloseState                            close_state{CloseState::Open};
    bool                                  stop_requested{false};
    size_t                                reserved_inflight{0};
    std::deque<std::shared_ptr<WorkItem>> work_queue;
    std::vector<TaskRequest>              inflight;
    std::thread                           worker;
};

TaskStream::TaskStream(Task task, engine::ImageStreamOptions options)
    : impl_(std::make_unique<Impl>(std::move(task), options))
{
}

TaskStream::TaskStream(TaskStream &&) noexcept            = default;
TaskStream &TaskStream::operator=(TaskStream &&) noexcept = default;

TaskStream::~TaskStream() noexcept
{
    if (impl_)
    {
        try
        {
            impl_->close();
        }
        catch (...)
        {
        }
    }
}

TaskRequest TaskStream::submit(const cv::Mat &image, std::chrono::milliseconds deadline)
{
    if (!impl_)
        throw Exception(Status::INVALID_OPERATION, "Task stream is closed");
    return impl_->submit(image, deadline);
}

engine::EngineMetricsSnapshot TaskStream::metrics() const
{
    if (!impl_)
        throw Exception(Status::INVALID_OPERATION, "Moved-from TaskStream");
    return impl_->metrics();
}

bool TaskStream::is_open() const noexcept
{
    return impl_ && impl_->isOpen();
}

void TaskStream::close()
{
    if (impl_)
        impl_->close();
}

} // namespace irt
