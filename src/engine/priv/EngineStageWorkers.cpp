#include "EngineStageWorkers.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <chrono>
#include <utility>

namespace irt::engine::priv {
namespace {

template<typename Pool>
class LeaderGuard final
{
public:
    explicit LeaderGuard(Pool &pool) noexcept
        : pool_(pool)
    {
    }

    ~LeaderGuard() noexcept
    {
        release();
    }

    LeaderGuard(const LeaderGuard &)            = delete;
    LeaderGuard &operator=(const LeaderGuard &) = delete;

    void release() noexcept
    {
        if (!active_)
        {
            return;
        }
        active_ = false;
        {
            std::lock_guard lock(pool_.mutex);
            pool_.leader_active = false;
        }
        pool_.cv.notify_all();
    }

    void disarm() noexcept
    {
        active_ = false;
    }

private:
    Pool &pool_;
    bool  active_{true};
};

} // namespace

EngineStageWorkers::EngineStageWorkers(const EngineConfig &config, std::shared_ptr<const PipelinePlan> pipeline,
                                       StageQueue &prepare_queue, StageQueue &gpu_queue,
                                       StageQueue &postprocess_queue, TicketPool &ticket_pool,
                                       CompletionOrder &completion_order, EngineMetricsFault &metrics_fault,
                                       const int fixed_batch_size, const EngineTestOptions test_options,
                                       FailureStateReader state_reader, FaultRecorder record_fault,
                                       BatchFinishedHandler batch_finished)
    : config_(config)
    , pipeline_(std::move(pipeline))
    , prepare_queue_(prepare_queue)
    , gpu_queue_(gpu_queue)
    , postprocess_queue_(postprocess_queue)
    , ticket_pool_(ticket_pool)
    , completion_order_(completion_order)
    , metrics_fault_(metrics_fault)
    , fixed_batch_size_(fixed_batch_size)
    , test_options_(test_options)
    , state_reader_(std::move(state_reader))
    , record_fault_(std::move(record_fault))
    , batch_finished_(std::move(batch_finished))
{
    if (!pipeline_ || !state_reader_ || !record_fault_ || !batch_finished_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "EngineStageWorkers requires a pipeline and lifecycle callbacks");
    }
}

EngineStageWorkers::~EngineStageWorkers() noexcept
{
    stopPrepare();
    stopPostprocess();
}

void EngineStageWorkers::startPrepare(const size_t worker_count, WorkerCreationHook before_create)
{
    std::lock_guard lock(lifecycle_mutex_);
    if (!prepare_workers_.empty())
    {
        return;
    }

    try
    {
        {
            std::lock_guard pool_lock(prepare_pool_.mutex);
            prepare_pool_.jobs.clear();
            prepare_pool_.leader_active   = false;
            prepare_pool_.queue_exhausted = false;
            prepare_pool_.worker_count    = worker_count;
        }
        prepare_workers_.reserve(worker_count);
        for (size_t index = 0; index < worker_count; ++index)
        {
            if (before_create)
            {
                before_create(index);
            }
            prepare_workers_.emplace_back([this, operators = pipeline_->createOperators()]() mutable
                                           { prepareLoop(std::move(operators)); });
        }
    }
    catch (...)
    {
        prepare_queue_.close();
        ticket_pool_.abort();
        prepare_pool_.cv.notify_all();
        joinWorkers(prepare_workers_);
        throw;
    }
}

void EngineStageWorkers::startPostprocess(const size_t worker_count, WorkerCreationHook before_create)
{
    std::lock_guard lock(lifecycle_mutex_);
    if (!postprocess_workers_.empty())
    {
        return;
    }

    try
    {
        {
            std::lock_guard pool_lock(postprocess_pool_.mutex);
            postprocess_pool_.jobs.clear();
            postprocess_pool_.leader_active   = false;
            postprocess_pool_.queue_exhausted = false;
            postprocess_pool_.worker_count    = worker_count;
        }
        postprocess_workers_.reserve(worker_count);
        for (size_t index = 0; index < worker_count; ++index)
        {
            if (before_create)
            {
                before_create(index);
            }
            postprocess_workers_.emplace_back([this, operators = pipeline_->createOperators()]() mutable
                                               { postprocessLoop(std::move(operators)); });
        }
    }
    catch (...)
    {
        postprocess_queue_.close();
        postprocess_pool_.cv.notify_all();
        joinWorkers(postprocess_workers_);
        throw;
    }
}

void EngineStageWorkers::stopPrepare(const bool abort_pool) noexcept
{
    std::lock_guard lock(lifecycle_mutex_);
    prepare_queue_.close();
    if (abort_pool)
    {
        ticket_pool_.abort();
    }
    prepare_pool_.cv.notify_all();
    joinWorkers(prepare_workers_);
}

void EngineStageWorkers::stopPostprocess() noexcept
{
    std::lock_guard lock(lifecycle_mutex_);
    postprocess_queue_.close();
    postprocess_pool_.cv.notify_all();
    joinWorkers(postprocess_workers_);
}

void EngineStageWorkers::joinWorkers(std::vector<std::thread> &workers) noexcept
{
    for (auto &worker : workers)
    {
        if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
        {
            worker.join();
        }
    }
    std::erase_if(workers, [](const std::thread &worker) { return !worker.joinable(); });
}

EngineStageWorkers::Snapshot EngineStageWorkers::snapshot() const
{
    std::lock_guard lock(lifecycle_mutex_);
    Snapshot result;
    result.prepare_worker_count       = prepare_workers_.size();
    result.postprocess_worker_count   = postprocess_workers_.size();
    result.joinable_prepare_workers   = static_cast<size_t>(std::count_if(
        prepare_workers_.begin(), prepare_workers_.end(), [](const std::thread &worker) { return worker.joinable(); }));
    result.joinable_postprocess_workers = static_cast<size_t>(std::count_if(
        postprocess_workers_.begin(), postprocess_workers_.end(),
        [](const std::thread &worker) { return worker.joinable(); }));
    return result;
}

bool EngineStageWorkers::removeInvalidBeforeSubmit(BatchState &batch)
{
    const auto now = std::chrono::steady_clock::now();
    auto       first_invalid = std::remove_if(
        batch.requests.begin(), batch.requests.end(), [&](const RequestPtr &request)
        {
            if (request->cancelled.load())
            {
                request->external_inputs.clear();
                completion_order_.completeFailure(request, cancelledError(), FailureKind::Cancelled);
                return true;
            }
            if (request->deadline <= now)
            {
                request->external_inputs.clear();
                completion_order_.completeFailure(request, timeoutError(), FailureKind::TimedOut);
                return true;
            }
            return false;
        });
    batch.requests.erase(first_invalid, batch.requests.end());
    return !batch.requests.empty();
}

bool EngineStageWorkers::prepareBatch(const BatchPtr &batch)
{
    if (!removeInvalidBeforeSubmit(*batch))
    {
        finishBatch(batch);
        return false;
    }
    batch->actual_batch = static_cast<int>(batch->requests.size());
    if (batch->actual_batch < config_.min_batch_size)
    {
        failBatch(batch, std::make_exception_ptr(
                             irt::Exception(irt::Status::NOT_READY, "Not enough requests to satisfy the minimum batch size")));
        finishBatch(batch);
        return false;
    }
    if (fixed_batch_size_ > 0)
    {
        if (batch->actual_batch != fixed_batch_size_ && config_.static_batch_policy == StaticBatchPolicy::Reject)
        {
            failBatch(batch, std::make_exception_ptr(
                                 irt::Exception(irt::Status::NOT_READY, "Fixed TensorRT batch requires padding")));
            finishBatch(batch);
            return false;
        }
        batch->execution_batch = fixed_batch_size_;
    }
    else
    {
        batch->execution_batch = batch->actual_batch;
    }
    batch->request_tensor_shapes.assign(static_cast<size_t>(batch->actual_batch), {});
    return true;
}

void EngineStageWorkers::prepareLoop(std::vector<std::unique_ptr<IOperator>> operators)
{
    for (;;)
    {
        std::shared_ptr<PrepareJob> job;
        int                         slice_index   = -1;
        bool                        became_leader = false;
        {
            std::unique_lock lock(prepare_pool_.mutex);
            for (;;)
            {
                for (auto &candidate : prepare_pool_.jobs)
                {
                    if (!candidate->aborted.load(std::memory_order_acquire)
                        && candidate->next_index < candidate->total_items)
                    {
                        job         = candidate;
                        slice_index = candidate->next_index++;
                        break;
                    }
                }
                if (job)
                {
                    break;
                }
                if (!prepare_pool_.leader_active && !prepare_pool_.queue_exhausted)
                {
                    prepare_pool_.leader_active = true;
                    became_leader               = true;
                    break;
                }
                if (prepare_pool_.queue_exhausted)
                {
                    return;
                }
                prepare_pool_.cv.wait(lock);
            }
        }
        if (job)
        {
            runPrepareSlice(operators, job, slice_index);
            continue;
        }
        if (became_leader)
        {
            runPrepareLeader(operators);
        }
    }
}

void EngineStageWorkers::runPrepareLeader(std::vector<std::unique_ptr<IOperator>> &operators)
{
    LeaderGuard<PreparePool> leader(prepare_pool_);
    auto                     batch = prepare_queue_.waitPop();
    if (!batch)
    {
        {
            std::lock_guard lock(prepare_pool_.mutex);
            prepare_pool_.queue_exhausted = true;
            prepare_pool_.leader_active   = false;
            leader.disarm();
        }
        prepare_pool_.cv.notify_all();
        return;
    }
    if (state_reader_())
    {
        leader.release();
        failBatch(batch, failedError());
        finishBatch(batch);
        return;
    }
    if (!prepareBatch(batch))
    {
        leader.release();
        return;
    }

    std::shared_ptr<PrepareJob> parallel_job;
    try
    {
        auto *ticket = ticket_pool_.acquireInput();
        if (ticket == nullptr)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION, "Pinned input pool is stopping");
        }
        batch->input_ticket           = ticket;
        batch->cpu_preprocess_started = std::chrono::steady_clock::now();

        if (batch->actual_batch <= 1 || prepare_pool_.worker_count <= 1)
        {
            leader.release();
            for (int request_index = 0; request_index < batch->actual_batch; ++request_index)
            {
                executeCpuPreprocessRequest(operators, pipeline_->nodes(), *batch, request_index, config_.resolvedDeviceId(),
                                            ticket->tensors);
            }
            batch->cpu_preprocess_finished = std::chrono::steady_clock::now();
            if (!gpu_queue_.push(batch))
            {
                ticket_pool_.releaseInput(batch->input_ticket);
                batch->input_ticket = nullptr;
                failBatch(batch, std::make_exception_ptr(
                                     irt::Exception(irt::Status::INVALID_OPERATION, "GPU queue is closed")));
                finishBatch(batch);
            }
            return;
        }

        auto job         = std::make_shared<PrepareJob>();
        job->batch       = batch;
        job->total_items = batch->actual_batch;
        job->next_index  = 1;
        job->remaining   = job->total_items;
        {
            std::lock_guard lock(prepare_pool_.mutex);
            prepare_pool_.jobs.push_back(job);
            prepare_pool_.leader_active = false;
            leader.disarm();
        }
        parallel_job = std::move(job);
    }
    catch (...)
    {
        leader.release();
        const auto error = std::current_exception();
        if (batch)
        {
            record_fault_(FaultStage::CpuPreprocess, -1,
                          batch->requests.empty() ? nullptr : batch->requests.front(), error, false);
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            failBatch(batch, error);
            finishBatch(batch);
        }
        return;
    }

    prepare_pool_.cv.notify_all();
    runPrepareSlice(operators, parallel_job, 0);
}

void EngineStageWorkers::runPrepareSlice(std::vector<std::unique_ptr<IOperator>> &operators,
                                         const std::shared_ptr<PrepareJob> &job, const int slice_index)
{
    if (!job->aborted.load(std::memory_order_acquire))
    {
        try
        {
            executeCpuPreprocessRequest(operators, pipeline_->nodes(), *job->batch, slice_index, config_.resolvedDeviceId(),
                                        job->batch->input_ticket->tensors);
        }
        catch (...)
        {
            {
                std::lock_guard err_lock(job->error_mutex);
                if (!job->first_error)
                {
                    job->first_error    = std::current_exception();
                    job->failed_request = job->batch->requests[static_cast<size_t>(slice_index)];
                }
            }
            job->aborted.store(true, std::memory_order_release);
        }
    }

    bool finalize = false;
    {
        std::lock_guard lock(prepare_pool_.mutex);
        if (job->aborted.load(std::memory_order_acquire) && job->next_index < job->total_items)
        {
            const int skipped = job->total_items - job->next_index;
            job->next_index   = job->total_items;
            job->remaining -= skipped;
        }
        if (--job->remaining == 0)
        {
            finalize = true;
            const auto it = std::find(prepare_pool_.jobs.begin(), prepare_pool_.jobs.end(), job);
            if (it != prepare_pool_.jobs.end())
            {
                prepare_pool_.jobs.erase(it);
            }
        }
    }
    if (finalize)
    {
        finalizePrepareJob(*job);
        prepare_pool_.cv.notify_all();
    }
}

void EngineStageWorkers::finalizePrepareJob(PrepareJob &job)
{
    auto &batch = job.batch;
    if (job.first_error)
    {
        const auto request = job.failed_request ? job.failed_request
                                                : (batch->requests.empty() ? nullptr : batch->requests.front());
        record_fault_(FaultStage::CpuPreprocess, -1, request, job.first_error, false);
        ticket_pool_.releaseInput(batch->input_ticket);
        batch->input_ticket = nullptr;
        failBatch(batch, job.first_error);
        finishBatch(batch);
        return;
    }

    batch->cpu_preprocess_finished = std::chrono::steady_clock::now();
    if (!gpu_queue_.push(batch))
    {
        ticket_pool_.releaseInput(batch->input_ticket);
        batch->input_ticket = nullptr;
        failBatch(batch, std::make_exception_ptr(
                             irt::Exception(irt::Status::INVALID_OPERATION, "GPU queue is closed")));
        finishBatch(batch);
    }
}

void EngineStageWorkers::completeRequestSuccess(const RequestPtr &request, InferenceResult result)
{
    const bool      duplicate        = test_options_.duplicate_completion;
    InferenceResult duplicate_result = duplicate ? result : InferenceResult{};
    completion_order_.completeSuccess(request, std::move(result));
    if (duplicate)
    {
        completion_order_.completeSuccess(request, std::move(duplicate_result));
    }
}

void EngineStageWorkers::completeRequestFailure(const RequestPtr &request, const std::exception_ptr error,
                                                const FailureKind kind)
{
    completion_order_.completeFailure(request, error, kind);
    if (test_options_.duplicate_completion)
    {
        completion_order_.completeFailure(request, error, kind);
    }
}

void EngineStageWorkers::postprocessLoop(std::vector<std::unique_ptr<IOperator>> operators)
{
    for (;;)
    {
        std::shared_ptr<PostprocessJob> job;
        int                             slice_index   = -1;
        bool                            became_leader = false;
        {
            std::unique_lock lock(postprocess_pool_.mutex);
            for (;;)
            {
                for (auto &candidate : postprocess_pool_.jobs)
                {
                    if (candidate->next_index < candidate->total_items)
                    {
                        job         = candidate;
                        slice_index = candidate->next_index++;
                        break;
                    }
                }
                if (job)
                {
                    break;
                }
                if (!postprocess_pool_.leader_active && !postprocess_pool_.queue_exhausted)
                {
                    postprocess_pool_.leader_active = true;
                    became_leader                   = true;
                    break;
                }
                if (postprocess_pool_.queue_exhausted)
                {
                    return;
                }
                postprocess_pool_.cv.wait(lock);
            }
        }
        if (job)
        {
            runPostprocessSlice(operators, job, slice_index);
            continue;
        }
        if (became_leader)
        {
            runPostprocessLeader(operators);
        }
    }
}

void EngineStageWorkers::runPostprocessLeader(std::vector<std::unique_ptr<IOperator>> &operators)
{
    LeaderGuard<PostprocessPool> leader(postprocess_pool_);
    auto                         batch = postprocess_queue_.waitPop();
    if (!batch)
    {
        {
            std::lock_guard lock(postprocess_pool_.mutex);
            postprocess_pool_.queue_exhausted = true;
            postprocess_pool_.leader_active   = false;
            leader.disarm();
        }
        postprocess_pool_.cv.notify_all();
        return;
    }

    batch->cpu_postprocess_started = std::chrono::steady_clock::now();
    TensorViewMap tensors;
    try
    {
        tensors = buildPostprocessTensorViews(batch, *pipeline_);
    }
    catch (...)
    {
        leader.release();
        const auto error = std::current_exception();
        record_fault_(FaultStage::CpuPostprocess, batch->device_id,
                      batch->requests.empty() ? nullptr : batch->requests.front(), error, false);
        failBatch(batch, error);
        batch->cpu_postprocess_finished = std::chrono::steady_clock::now();
        ticket_pool_.releaseOutput(batch->output_ticket);
        batch->output_ticket = nullptr;
        recordBatchMetrics(*batch);
        finishBatch(batch);
        return;
    }

    if (batch->actual_batch <= 1 || postprocess_pool_.worker_count <= 1)
    {
        leader.release();
        for (int batch_index = 0; batch_index < batch->actual_batch; ++batch_index)
        {
            try
            {
                processPostprocessRequest(
                    operators, batch, *pipeline_, tensors, batch_index,
                    [this](const RequestPtr &request, InferenceResult result)
                    { completeRequestSuccess(request, std::move(result)); },
                    [this](const RequestPtr &request, const std::exception_ptr error, const FailureKind kind)
                    { completeRequestFailure(request, error, kind); });
            }
            catch (...)
            {
                const auto  error   = std::current_exception();
                const auto &request = batch->requests[static_cast<size_t>(batch_index)];
                record_fault_(FaultStage::CpuPostprocess, batch->device_id, request, error, false);
                completeRequestFailure(request, error, FailureKind::Failed);
            }
        }
        batch->cpu_postprocess_finished = std::chrono::steady_clock::now();
        ticket_pool_.releaseOutput(batch->output_ticket);
        batch->output_ticket = nullptr;
        recordBatchMetrics(*batch);
        finishBatch(batch);
        return;
    }

    auto job         = std::make_shared<PostprocessJob>();
    job->batch       = std::move(batch);
    job->tensors     = std::move(tensors);
    job->total_items = job->batch->actual_batch;
    job->next_index  = 1;
    job->remaining   = job->total_items;
    {
        std::lock_guard lock(postprocess_pool_.mutex);
        postprocess_pool_.jobs.push_back(job);
        postprocess_pool_.leader_active = false;
        leader.disarm();
    }
    postprocess_pool_.cv.notify_all();
    runPostprocessSlice(operators, job, 0);
}

void EngineStageWorkers::runPostprocessSlice(std::vector<std::unique_ptr<IOperator>> &operators,
                                             const std::shared_ptr<PostprocessJob> &job, const int slice_index)
{
    try
    {
        processPostprocessRequest(
            operators, job->batch, *pipeline_, job->tensors, slice_index,
            [this](const RequestPtr &request, InferenceResult result)
            { completeRequestSuccess(request, std::move(result)); },
            [this](const RequestPtr &request, const std::exception_ptr error, const FailureKind kind)
            { completeRequestFailure(request, error, kind); });
    }
    catch (...)
    {
        const auto  error   = std::current_exception();
        const auto &request = job->batch->requests[static_cast<size_t>(slice_index)];
        record_fault_(FaultStage::CpuPostprocess, job->batch->device_id, request, error, false);
        completeRequestFailure(request, error, FailureKind::Failed);
    }

    bool finalize = false;
    {
        std::lock_guard lock(postprocess_pool_.mutex);
        if (--job->remaining == 0)
        {
            finalize      = true;
            const auto it = std::find(postprocess_pool_.jobs.begin(), postprocess_pool_.jobs.end(), job);
            if (it != postprocess_pool_.jobs.end())
            {
                postprocess_pool_.jobs.erase(it);
            }
        }
    }
    if (finalize)
    {
        finalizePostprocessJob(*job);
        postprocess_pool_.cv.notify_all();
    }
}

void EngineStageWorkers::finalizePostprocessJob(PostprocessJob &job)
{
    job.batch->cpu_postprocess_finished = std::chrono::steady_clock::now();
    ticket_pool_.releaseOutput(job.batch->output_ticket);
    job.batch->output_ticket = nullptr;
    recordBatchMetrics(*job.batch);
    finishBatch(job.batch);
}

void EngineStageWorkers::failBatch(const BatchPtr &batch, const std::exception_ptr error)
{
    if (!batch)
    {
        return;
    }
    for (const auto &request : batch->requests)
    {
        request->external_inputs.clear();
        const bool cancelled = request->cancelled.load();
        completion_order_.completeFailure(request, cancelled ? cancelledError() : error,
                                          cancelled ? FailureKind::Cancelled : FailureKind::Failed);
    }
}

void EngineStageWorkers::finishBatch(const BatchPtr &batch)
{
    if (metrics_fault_.finishBatch(batch) && batch_finished_)
    {
        batch_finished_();
    }
}

void EngineStageWorkers::recordBatchMetrics(const BatchState &batch)
{
    metrics_fault_.recordBatchLatency(batch);
}

} // namespace irt::engine::priv
