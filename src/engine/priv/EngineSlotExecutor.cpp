#include "EngineSlotExecutor.hpp"

#include "EngineExecution.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <chrono>
#include <utility>

namespace irt::engine::priv {
namespace {
// A worker may request shutdown; the owning thread performs the joins and destroys sessions.
thread_local const SlotExecutor *current_executor = nullptr;
} // namespace

SlotExecutor::SlotExecutor(const PipelinePlan &pipeline, StageQueue &gpu_queue, StageQueue &postprocess_queue,
                           TicketPool &ticket_pool, std::vector<std::unique_ptr<Slot>> slots,
                           EngineTestOptions test_options, FailureStateReader state_reader,
                           BatchFailureHandler fail_batch, FaultRecorder record_fault,
                           FailureTransition transition_failed, BatchFinishedHandler finish_batch)
    : pipeline_(pipeline)
    , gpu_queue_(gpu_queue)
    , postprocess_queue_(postprocess_queue)
    , ticket_pool_(ticket_pool)
    , slots_(std::move(slots))
    , test_options_(test_options)
    , state_reader_(std::move(state_reader))
    , fail_batch_(std::move(fail_batch))
    , record_fault_(std::move(record_fault))
    , transition_failed_(std::move(transition_failed))
    , finish_batch_(std::move(finish_batch))
{
    if (slots_.empty() || !state_reader_ || !fail_batch_ || !record_fault_ || !transition_failed_ || !finish_batch_)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "SlotExecutor requires slots and all lifecycle callbacks");
    }
    if (!slots_.front()) throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Empty execution slot");
    execution_domain_ = slots_.front()->execution_domain;
    for (const auto &slot : slots_)
    {
        if (!slot)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SlotExecutor cannot own an empty slot");
        }
        if (slot->execution_domain != execution_domain_)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "SlotExecutor cannot mix Host and Device execution slots");
        }
        idle_slots_.push_back(slot.get());
    }
}

SlotExecutor::~SlotExecutor() noexcept
{
    stop();
}

void SlotExecutor::startDispatcher()
{
    std::lock_guard lock(lifecycle_mutex_);
    if (dispatcher_started_)
    {
        return;
    }
    if (stop_requested_.load())
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "SlotExecutor has already stopped");
    }
    dispatcher_started_ = true;
    try
    {
        if (execution_domain_ == ExecutionDomain::Host)
        {
            host_workers_.reserve(slots_.size());
            for (const auto &slot : slots_)
            {
                host_workers_.emplace_back([this, slot_ptr = slot.get()] { hostWorkerLoop(*slot_ptr); });
            }
        }
        else
        {
            dispatcher_ = std::thread([this] { dispatcherLoop(); });
        }
    }
    catch (...)
    {
        stop_requested_.store(true);
        gpu_queue_.close();
        for (auto &worker : host_workers_)
        {
            if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
            {
                worker.join();
            }
        }
        host_workers_.clear();
        dispatcher_started_ = false;
        throw;
    }
}

void SlotExecutor::startCompletionWorkers(std::function<void(size_t)> before_create)
{
    std::lock_guard lock(lifecycle_mutex_);
    if (stop_requested_.load()) throw irt::Exception(irt::Status::INVALID_OPERATION, "SlotExecutor has stopped");
    if (execution_domain_ == ExecutionDomain::Host || !completion_workers_.empty()) return;
    try
    {
        completion_workers_.reserve(slots_.size());
        for (const auto &slot : slots_)
        {
            if (before_create) before_create(completion_workers_.size());
            completion_workers_.emplace_back([this, ptr = slot.get()] { completeSlot(*ptr); });
        }
    }
    catch (...)
    {
        stop_requested_.store(true);
        gpu_queue_.close();
        notifyFailure();
        closeCompletionWorkers();
        throw;
    }
}

void SlotExecutor::closeCompletionWorkers() noexcept
{
    for (auto &slot : slots_)
    {
        std::lock_guard lock(slot->mutex);
        slot->dispatch_closed = true;
        slot->dispatched.notify_one();
    }
    for (auto &worker : completion_workers_)
        if (worker.joinable()) worker.join();
    completion_workers_.clear();
}

void SlotExecutor::stop() noexcept
{
    if (current_executor == this)
    {
        stop_requested_.store(true);
        gpu_queue_.close();
        return;
    }
    std::lock_guard lifecycle_lock(lifecycle_mutex_);
    stop_requested_.store(true);
    gpu_queue_.close();
    slot_condition_.notify_all();

    if (dispatcher_.joinable() && dispatcher_.get_id() != std::this_thread::get_id())
    {
        dispatcher_.join();
    }
    for (auto &worker : host_workers_)
    {
        if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
        {
            worker.join();
        }
    }
    host_workers_.clear();

    closeCompletionWorkers();

    for (auto &slot : slots_)
    {
        if (slot)
        {
            synchronizeSlot(*slot);
            slot->context.reset();
        }
    }
}

void SlotExecutor::notifyFailure() noexcept
{
    std::lock_guard lock(slot_mutex_);
    failure_requested_.store(true);
    slot_condition_.notify_all();
}

SlotExecutor::Snapshot SlotExecutor::snapshot() const
{
    std::lock_guard lifecycle_lock(lifecycle_mutex_);
    std::lock_guard slot_lock(slot_mutex_);
    size_t active_slot_count = 0;
    for (const auto &slot : slots_)
    {
        std::lock_guard lock(slot->mutex);
        if (slot->active_batch)
        {
            ++active_slot_count;
        }
    }
    const size_t joinable_host_workers = static_cast<size_t>(std::count_if(
        host_workers_.begin(), host_workers_.end(), [](const std::thread &worker) { return worker.joinable(); }));
    return {slots_.size(), idle_slots_.size(), active_slot_count, dispatcher_.joinable(),
            completion_workers_.size(), host_workers_.size(), joinable_host_workers,
            static_cast<size_t>(std::count_if(completion_workers_.begin(), completion_workers_.end(),
                [](const std::thread &worker) { return worker.joinable(); }))};
}

Slot *SlotExecutor::acquireIdleSlot()
{
    std::unique_lock lock(slot_mutex_);
    slot_condition_.wait(lock, [this]
                          { return failure_requested_.load() || !idle_slots_.empty(); });
    if (failure_requested_.load() || idle_slots_.empty())
    {
        return nullptr;
    }
    auto *slot = idle_slots_.front();
    idle_slots_.pop_front();
    return slot;
}

void SlotExecutor::returnSlot(Slot &slot)
{
    {
        std::lock_guard lock(slot_mutex_);
        idle_slots_.push_back(&slot);
    }
    slot_condition_.notify_one();
}

void SlotExecutor::synchronizeSlot(Slot &slot) const noexcept
{
#if INFERRT_ENABLE_CUDA
    if (!slot.uses_cuda)
    {
        return;
    }
    cudaSetDevice(slot.device_id);
    if (slot.h2d_stream != nullptr)
    {
        cudaStreamSynchronize(slot.h2d_stream);
    }
    if (slot.compute_stream != nullptr)
    {
        cudaStreamSynchronize(slot.compute_stream);
    }
    if (slot.d2h_stream != nullptr)
    {
        cudaStreamSynchronize(slot.d2h_stream);
    }
#else
    (void)slot;
#endif
}

void SlotExecutor::dispatcherLoop()
{
    current_executor = this;
    for (;;)
    {
        auto batch = gpu_queue_.waitPop();
        if (!batch)
        {
            break;
        }
        if (state_reader_())
        {
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            fail_batch_(batch, std::make_exception_ptr(
                                  irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine failed")));
            finish_batch_(batch);
            continue;
        }

        auto *output_ticket = ticket_pool_.acquireOutput();
        if (output_ticket == nullptr)
        {
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            fail_batch_(batch, std::make_exception_ptr(
                                  irt::Exception(irt::Status::INVALID_OPERATION, "Pinned output pool is stopping")));
            finish_batch_(batch);
            continue;
        }
        batch->output_ticket = output_ticket;

        auto *slot = acquireIdleSlot();
        if (slot == nullptr)
        {
            ticket_pool_.releaseInput(batch->input_ticket);
            ticket_pool_.releaseOutput(batch->output_ticket);
            batch->input_ticket  = nullptr;
            batch->output_ticket = nullptr;
            fail_batch_(batch, std::make_exception_ptr(
                                  irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine failed")));
            finish_batch_(batch);
            continue;
        }

        try
        {
#if INFERRT_ENABLE_CUDA
            setEngineCudaDevice(slot->device_id);
            dispatchGpuBatch(*slot, batch, pipeline_);
            std::lock_guard lock(slot->mutex);
            slot->active_batch = batch;
            slot->dispatched.notify_one();
#else
            throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                                 "Device slot dispatch is unavailable in a CPU-only build");
#endif
        }
        catch (...)
        {
            const auto error = std::current_exception();
            record_fault_(FaultStage::GpuDispatch, slot->device_id,
                          batch->requests.empty() ? nullptr : batch->requests.front(), error, state_reader_());
            synchronizeSlot(*slot);
            ticket_pool_.releaseInput(batch->input_ticket);
            ticket_pool_.releaseOutput(batch->output_ticket);
            batch->input_ticket  = nullptr;
            batch->output_ticket = nullptr;
            fail_batch_(batch, error);
            finish_batch_(batch);
            returnSlot(*slot);
        }
    }

}

void SlotExecutor::hostWorkerLoop(Slot &slot)
{
    current_executor = this;
    for (;;)
    {
        auto batch = gpu_queue_.waitPop();
        if (!batch)
        {
            break;
        }
        if (state_reader_())
        {
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            fail_batch_(batch, std::make_exception_ptr(
                                  irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine failed")));
            finish_batch_(batch);
            continue;
        }

        auto *output_ticket = ticket_pool_.acquireOutput();
        if (output_ticket == nullptr)
        {
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            fail_batch_(batch, std::make_exception_ptr(
                                  irt::Exception(irt::Status::INVALID_OPERATION, "Output ticket pool is stopping")));
            finish_batch_(batch);
            continue;
        }
        batch->output_ticket = output_ticket;

        {
            std::lock_guard slot_lock(slot_mutex_);
            const auto      it = std::find(idle_slots_.begin(), idle_slots_.end(), &slot);
            if (it != idle_slots_.end())
            {
                idle_slots_.erase(it);
            }
        }
        {
            std::lock_guard lock(slot.mutex);
            slot.active_batch = batch;
        }

        try
        {
            if (slot.uses_cuda)
            {
#if INFERRT_ENABLE_CUDA
                setEngineCudaDevice(slot.device_id);
                auto tensors = slot.device_tensors;
                tensors.insert(batch->input_ticket->tensors.begin(), batch->input_ticket->tensors.end());
                ResultMap ignored;
                for (auto stage : {PipelineStage::H2D, PipelineStage::CUDA_PREPROCESS, PipelineStage::MODEL_INPUT_D2H})
                    executePipelineStage(slot, pipeline_.nodes(), stage, *batch, slot.device_id,
                                         slot.compute_stream, tensors, ignored);
                checkEngineCuda(cudaEventRecord(slot.d2h_done, slot.compute_stream), "Record prepared input download");
                checkEngineCuda(cudaEventSynchronize(slot.d2h_done), "Wait for host model input");
                for (const auto &node : pipeline_.nodes())
                    if (node.contract.stage == PipelineStage::MODEL_INPUT_D2H)
                        for (const auto &name : node.config.outputs)
                            batch->d2h_bytes += size_t(batch->actual_batch) * tensors.at(name).bytes_per_request;
#else
                throw irt::Exception(irt::Status::ERROR_NOT_IMPLEMENTED,
                                     "CUDA staging is unavailable in a CPU-only build");
#endif
            }
            executeHostBatch(slot, batch, pipeline_);
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            {
                std::lock_guard lock(slot.mutex);
                slot.active_batch.reset();
            }
            returnSlot(slot);
            if (!postprocess_queue_.push(batch))
            {
                ticket_pool_.releaseOutput(batch->output_ticket);
                batch->output_ticket = nullptr;
                fail_batch_(batch, std::make_exception_ptr(
                                      irt::Exception(irt::Status::INVALID_OPERATION, "Postprocess queue is closed")));
                finish_batch_(batch);
            }
        }
        catch (...)
        {
            const auto error = std::current_exception();
            synchronizeSlot(slot);
            record_fault_(FaultStage::GpuDispatch, slot.device_id,
                          batch->requests.empty() ? nullptr : batch->requests.front(), error, state_reader_());
            {
                std::lock_guard lock(slot.mutex);
                slot.active_batch.reset();
            }
            ticket_pool_.releaseInput(batch->input_ticket);
            ticket_pool_.releaseOutput(batch->output_ticket);
            batch->input_ticket  = nullptr;
            batch->output_ticket = nullptr;
            fail_batch_(batch, error);
            finish_batch_(batch);
            returnSlot(slot);
        }
    }
}

void SlotExecutor::completeSlot(Slot &slot)
{
    current_executor = this;
#if !INFERRT_ENABLE_CUDA
    (void)slot;
#else
    for (;;)
    {
        BatchPtr batch;
        {
            std::unique_lock lock(slot.mutex);
            slot.dispatched.wait(lock, [&] { return slot.dispatch_closed || slot.active_batch; });
            if (!slot.active_batch) return;
            batch = slot.active_batch;
        }
        auto status = cudaSetDevice(slot.device_id);
        if (status == cudaSuccess) status = cudaEventSynchronize(slot.h2d_done);
        if (status == cudaSuccess)
        {
            ticket_pool_.releaseInput(batch->input_ticket);
            batch->input_ticket = nullptr;
            status = cudaEventSynchronize(slot.d2h_done);
        }
        bool injected = status == cudaSuccess && test_options_.completion_fatal && !completion_fault_injected_.exchange(true);
        if (injected && test_options_.completion_fatal_delay_ms > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(test_options_.completion_fatal_delay_ms));
        const bool failed = injected || status != cudaSuccess;
        if (failed)
        {
            const bool fatal = injected || isFatalCudaError(status);
            if (fatal) transition_failed_();
            synchronizeSlot(slot);
            batch->releaseExternalInputs();
            const auto error = std::make_exception_ptr(irt::Exception(irt::Status::ERROR_INTERNAL, "%s",
                injected ? "Injected completion worker failure" : cudaGetErrorString(status)));
            ticket_pool_.releaseInput(batch->input_ticket);
            ticket_pool_.releaseOutput(batch->output_ticket);
            batch->input_ticket = nullptr;
            batch->output_ticket = nullptr;
            record_fault_(FaultStage::CompletionPoll, slot.device_id,
                          batch->requests.empty() ? nullptr : batch->requests.front(), error, fatal);
            fail_batch_(batch, error);
            finish_batch_(batch);
        }
        else
        {
            batch->gpu_finished = std::chrono::steady_clock::now();
            batch->releaseExternalInputs();
        }
        {
            std::lock_guard lock(slot.mutex);
            slot.active_batch.reset();
        }
        returnSlot(slot);
        if (!failed && !postprocess_queue_.push(batch))
        {
            ticket_pool_.releaseOutput(batch->output_ticket);
            batch->output_ticket = nullptr;
            fail_batch_(batch, std::make_exception_ptr(irt::Exception(irt::Status::INVALID_OPERATION, "Postprocess queue is closed")));
            finish_batch_(batch);
        }
    }
#endif // INFERRT_ENABLE_CUDA
}

} // namespace irt::engine::priv
